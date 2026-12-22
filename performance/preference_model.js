'use strict';

const {network}=require('./correction_model');
const {estimate,wilson}=require('./rollout_report');
const {plan}=require('./preference_data');

const mean=values=>values.reduce((a,b)=>a+b,0)/values.length;
const variants=['high','curriculum','transformer'];

function vectors(row,kind) {
    const context=kind==='transformer'?row.embedding:[];
    return row.actions.map(action=>action.concat(context));
}

function normalizer(rows,kind) {
    const inputs=rows.flatMap(row=>vectors(row,kind));
    const mean=inputs[0].map(()=>0),scale=mean.slice();
    for (const x of inputs) for (let k=0;k<x.length;k++) mean[k]+=x[k]/inputs.length;
    for (const x of inputs) for (let k=0;k<x.length;k++) scale[k]+=(x[k]-mean[k])**2/inputs.length;
    return {mean,scale:scale.map(s=>1/Math.max(0.15,Math.sqrt(s)))};
}

function normalize(model,row) {
    const {kind,norm}=model;
    return vectors(row,kind).map(x=>{
        if (x.length!==norm.mean.length || !x.every(Number.isFinite)) throw Error('invalid preference input');
        return [1,...x.map((v,k)=>Math.max(-3,Math.min(3,(v-norm.mean[k])*norm.scale[k]))*
            (k>=row.actions[0].length?0.25:1))];
    });
}

function dot(a,b) {
    let sum=0;
    for (let k=0;k<a.length;k++) sum+=a[k]*b[k];
    return sum;
}

function apply(net,x) {
    const h=net.hidden.map(w=>Math.tanh(dot(w,x)));
    return {x,h,score:dot(h,net.output)+dot(x,net.linear)};
}

function learn(net,[a,b],target,rate) {
    const left=apply(net,a),right=apply(net,b);
    const gap=right.score-left.score;
    const gradient=target-gap+0.08*(Math.sign(target)-Math.tanh(gap*5));
    const step=rate*Math.max(-1,Math.min(1,gradient));
    // paired derivatives evaluated at the same weights
    for (let j=0;j<net.hidden.length;j++) {
        const w=net.hidden[j],u=left.h[j],v=right.h[j];
        for (let k=0;k<w.length;k++)
            w[k]+=step*net.output[j]*((1-v*v)*b[k]-(1-u*u)*a[k]);
        net.output[j]+=step*(v-u);
    }
    for (let k=0;k<a.length;k++) net.linear[k]+=step*(b[k]-a[k]);
}

function train(rows,kind,initialSeed=54901) {
    if (!variants.includes(kind)) throw Error('unknown preference variant');
    const verified=rows.filter(r=>r.label.confirmed && r.label.first*r.label.repeat>0);
    const easy=verified.filter(r=>Math.abs(r.label.first)>=plan.margin);
    const fit=kind==='high'?easy:verified;
    if (!easy.length || !easy.some(r=>r.label.first>0) || !easy.some(r=>r.label.first<0))
        throw Error('missing verified action contrast');
    const model={kind,norm:normalizer(fit,kind),size:fit.length,easy:easy.length,members:[]};
    // audit outcomes are deliberately excluded from all updates
    const examples=fit.map(r=>({x:normalize(model,r),target:r.label.repeat,
        high:Math.abs(r.label.first)>=plan.margin,weight:Math.min(1,0.25+2*Math.abs(r.label.repeat))}));
    for (let j=0;j<5;j++) {
        let seed=initialSeed+j;
        const random=()=>((seed=Math.imul(1664525,seed)+1013904223>>>0)/4294967296);
        const width=model.norm.mean.length+1;
        const net=network(width,12,seed);
        net.linear=Array(width).fill(0);
        for (let epoch=0;epoch<14;epoch++) {
            const stage=epoch<5?examples.filter(e=>e.high):examples.slice();
            for (let k=stage.length-1;k>=0;k--) {
                const index=Math.floor(random()*(k+1));
                [stage[index],stage[k]]=[stage[k],stage[index]];
                const {x,target,weight}=stage[k];
                learn(net,x,target,0.0015*weight/(1+epoch/5));
            }
        }
        model.members.push(net);
    }
    return model;
}

function compare(model,row) {
    const [a,b]=normalize(model,row);
    const gaps=model.members.map(net=>apply(net,b).score-apply(net,a).score);
    const gap=mean(gaps);
    const spread=Math.sqrt(mean(gaps.map(v=>(v-gap)**2)));
    return {gap,spread,override:gap>0.05+spread && gaps.filter(g=>g>0).length>=4};
}

function evaluate(model,rows) {
    const predictions=rows.map(r=>({...compare(model,r),...r.label}));
    const verified=predictions.filter(r=>r.confirmed);
    const agree=(sample,score,target)=>wilson(sample.filter(r=>score(r)*target(r)>0).length,sample.length);
    const independent=verified.filter(r=>r.audit!==0);
    const decisive=predictions.filter(r=>r.first!==0);
    const change=predictions.filter(r=>r.override);
    const auditOverrides=verified.filter(r=>r.override);
    return {positions:rows.length,confirmed:verified.length,
        verifiedRank:agree(verified,r=>r.gap,r=>r.repeat),tacticalRank:agree(verified,()=>-1,r=>r.repeat),
        independentRank:agree(independent,r=>r.gap,r=>r.audit),
        independentTactical:agree(independent,()=>-1,r=>r.audit),
        allRank:agree(decisive,r=>r.gap,r=>r.first),allTactical:agree(decisive,()=>-1,r=>r.first),
        overrides:change.length,gainPerChange:estimate(change.map(r=>r.first)),
        gainPerPosition:estimate(predictions.map(r=>r.override?r.first:0)),
        auditGain:estimate(auditOverrides.map(r=>r.audit))};
}

function select(models,selection) {
    const candidates=models.map(model=>({model,metrics:evaluate(model,selection)}));
    const score=m=>m.overrides>=20 && m.verifiedRank && m.independentRank?
        m.gainPerPosition.value+0.1*(m.verifiedRank.rate+m.independentRank.rate):-Infinity;
    candidates.sort((a,b)=>score(b.metrics)-score(a.metrics));
    if (!Number.isFinite(score(candidates[0].metrics))) throw Error('insufficient selection coverage');
    return {model:candidates[0].model,selection:candidates.map(c=>({kind:c.model.kind,...c.metrics}))};
}

function generalizes(m) {
    return Boolean(m.verifiedRank?.n>=50 && m.verifiedRank.rate>=0.65 && m.verifiedRank.rate>m.tacticalRank.rate &&
        m.independentRank?.rate>m.independentTactical.rate && m.overrides>=20 &&
        m.gainPerChange.value>0 && m.auditGain?.value>0);
}

module.exports={variants,train,compare,evaluate,select,generalizes};

