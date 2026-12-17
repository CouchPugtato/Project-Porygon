'use strict';

const {auc}=require('./relation_probe');

const width=8,hidden=16;
const sigmoid=x=>1/(1+Math.exp(-x));
const zeros=n=>new Float64Array(n);

function initialize(variant='full') {
    let seed=516;
    const matrix=(n,m)=>Array.from({length:n*m},()=>{
        seed=(Math.imul(seed,1664525)+1013904223)>>>0;
        return (seed/4294967296-0.5)*Math.sqrt(6/m);
    });
    return {variant,w:{query:matrix(width,40),key:matrix(width,34),value:matrix(width,34),
        bias:Array(3).fill(0),mix:matrix(hidden,40+width),output:Array(hidden*5).fill(0)}};
}

function blank(w) {
    return Object.fromEntries(Object.entries(w).map(([k,v])=>[k,zeros(v.length)]));
}

function project(w,x,n,offset=0) {
    const out=zeros(n);
    for (let i=0;i<n;i++) {
        let v=0;
        for (let j=0;j<x.length;j++) v+=x[j]*w[offset++];
        out[i]=v;
    }
    return out;
}

function back(w,g,x,dy,dx) {
    let k=0;
    for (let i=0;i<dy.length;i++) for (let j=0;j<x.length;j++,k++) {
        g[k]+=dy[i]*x[j];
        if (dx) dx[j]+=dy[i]*w[k];
    }
}

function dot(a,b) {
    let v=0;
    for (let j=0;j<a.length;j++) v+=a[j]*b[j];
    return v;
}

function forward(model,c) {
    const {w,variant}=model;
    const q=project(w.query,c.x,width);
    const context=zeros(width);
    const edges=[];
    if (variant!=='plain') {
        let peak=-Infinity;
        for (const input of c.edges) {
            const x=variant==='mechanics'?input.map((v,i)=>i<18?v:0):input;
            const key=project(w.key,x,width),value=project(w.value,x,width);
            const role=x[1]?0:x[2]?1:2;
            const logit=dot(q,key)/Math.sqrt(width)+w.bias[role];
            peak=Math.max(peak,logit);
            edges.push({x,key,value,role,logit});
        }
        let sum=0;
        for (const e of edges) sum+=e.mass=Math.exp(e.logit-peak);
        for (const e of edges) {
            e.mass/=sum;
            for (let j=0;j<width;j++) context[j]+=e.mass*e.value[j];
        }
    }
    const input=Float64Array.from([...c.x,...context]);
    const h=project(w.mix,input,hidden).map(Math.tanh);
    const out=project(w.output,h,5);
    return {q,context,edges,input,h,out,x:c.x};
}

function backward(model,g,t,dy) {
    const w=model.w,dh=zeros(hidden),dx=zeros(t.input.length);
    back(w.output,g.output,t.h,dy,dh);
    for (let j=0;j<hidden;j++) dh[j]*=1-t.h[j]**2;
    back(w.mix,g.mix,t.input,dh,dx);
    const dc=dx.subarray(40),dq=zeros(width);
    for (const e of t.edges) {
        const dl=e.mass*(dot(dc,e.value)-dot(dc,t.context));
        g.bias[e.role]+=dl;
        const dk=zeros(width),dv=zeros(width);
        for (let j=0;j<width;j++) {
            const v=dl/Math.sqrt(width);
            dk[j]=v*t.q[j];
            dq[j]+=v*e.key[j];
            dv[j]=dc[j]*e.mass;
        }
        back(w.key,g.key,e.x,dk);
        back(w.value,g.value,e.x,dv);
    }
    back(w.query,g.query,t.x,dq);
}

function inference(model,row) {
    const tapes=row.candidates.map(c=>forward(model,c));
    const p=sigmoid(tapes[0].out[1]);
    let best=0;
    for (let i=1;i<tapes.length;i++) if (tapes[i].out[0]>tapes[best].out[0]) best=i;
    const gap=tapes[best].out[0]-tapes[0].out[0];
    return {p,choice:p>=0.6 && gap*p>0.055?best:0};
}

function metrics(model,rows) {
    let changed=0,correct=0,miss=0,unwanted=0,loss=0,regret=0;
    const samples=[];
    for (const r of rows) {
        const {choice,p}=inference(model,r);
        const y=Number(r.y>0);
        samples.push({p,y});
        changed+=Number(choice>0);
        correct+=Number(choice===r.y);
        miss+=Number(!choice&&y);
        unwanted+=Number(choice&&!y);
        const gap=r.scores[r.y]-r.scores[choice];
        regret+=gap;
        loss+=gap+0.04*(p-y)**2+0.04*Number(!y&&choice);
    }
    return {n:rows.length,accuracy:correct/rows.length,changed,miss,unwanted,regret:regret/rows.length,
        loss:loss/rows.length,auc:auc(samples)};
}

function category(row) {
    const kind=row.y?row.candidates[row.y].kind:'keep';
    const gap=Math.max(...row.scores.slice(1))-row.scores[0];
    return kind+(Math.abs(gap)<0.08?'Close':'Clear');
}

function gradient(model,g,r,weight) {
    const tapes=r.candidates.map(c=>forward(model,c));
    const d=tapes.map(()=>zeros(5));
    const p=sigmoid(tapes[0].out[1]);
    const keep=r.y===0;
    const penalty=keep?1+1.5*p:1;
    d[0][1]=0.045*penalty*(p-Number(!keep));
    const factor=weight*penalty/(tapes.length-1);
    for (let j=0;j<tapes.length;j++) if (j!==r.y) {
        const target=Math.max(0,r.scores[r.y]-r.scores[j]);
        const gap=tapes[r.y].out[0]-tapes[j].out[0];
        const margin=Math.min(0.2,0.03+target*0.6);
        const v=factor*(gap-target+0.5*Math.min(0,gap-margin));
        d[r.y][0]+=v;
        d[j][0]-=v;
    }
    // labels from later events supervise only the action that actually occurred
    if (model.variant!=='noaux') for (let k=0;k<3;k++) {
        if (r.aux[k]!==null) d[r.y][2+k]=0.018*(sigmoid(tapes[r.y].out[2+k])-r.aux[k]);
    }
    for (let i=0;i<tapes.length;i++) backward(model,g,tapes[i],d[i]);
}

function train(rows,validation,variant='full') {
    const model=initialize(variant),w=model.w;
    const g=blank(w),m=blank(w),v=blank(w);
    const counts=new Map(),order=rows.slice();
    for (const r of rows) counts.set(category(r),(counts.get(category(r))??0)+1);
    let best=structuredClone(model),epoch=0,step=0,seed=517;
    const curve=[metrics(model,validation)];
    for (let n=1;n<=12;n++) {
        for (let i=order.length-1;i>0;i--) {
            seed=(Math.imul(seed,1664525)+1013904223)>>>0;
            const j=seed%(i+1);
            [order[i],order[j]]=[order[j],order[i]];
        }
        for (let i=0;i<order.length;i++) {
            const r=order[i];
            const weight=Math.min(2,Math.sqrt(rows.length/(counts.size*counts.get(category(r)))));
            gradient(model,g,r,weight);
            if (i%32!==31 && i+1!==order.length) continue;
            step++;
            const rate=0.003*Math.sqrt(1-0.999**step)/(1-0.9**step);
            for (const key of Object.keys(w)) for (let j=0;j<w[key].length;j++) {
                const delta=g[key][j]/(i%32+1);
                m[key][j]=0.9*m[key][j]+0.1*delta;
                v[key][j]=0.999*v[key][j]+0.001*delta*delta;
                w[key][j]-=rate*m[key][j]/(Math.sqrt(v[key][j])+1e-8);
                g[key][j]=0;
            }
        }
        const result=metrics(model,validation);
        if (!Number.isFinite(result.loss)) throw Error('nonfinite relation loss');
        curve.push(result);
        if (result.loss<curve[epoch].loss-0.00005) {best=structuredClone(model);epoch=n;}
        if (n-epoch>=3) break;
    }
    return {model:best,epoch,curve,training:metrics(best,rows)};
}

module.exports={initialize,blank,forward,backward,inference,metrics,train};
