'use strict';

const {compare,train}=require('./preference_model');
const {mean}=require('./matched_pairs');

const modes=['existing','relations','attention'];
const seeds=[56801,56802,56803];

function randomFor(seed) {
    return ()=>((seed=Math.imul(1664525,seed)+1013904223>>>0)/4294967296);
}

function shuffled(rows,random) {
    const order=rows.slice();
    for (let i=order.length-1;i>0;i--) {
        const j=Math.floor(random()*(i+1));
        [order[i],order[j]]=[order[j],order[i]];
    }
    return order;
}

function related(x) {
    if (x.length!==62 || !x.every(Number.isFinite)) throw Error('expected public action features');
    const [swap,guard,focus,tera]=[x[1],x[2],x[5],x[6]];
    const [risk,taken,saved,exposed]=[x[25],x[27],x[29],x[31]];
    const [hit,fast,safe,friendly]=[x[33],x[35],x[37],x[39]];
    const [kos,overkill,earlyKos]=[x[50],x[51],x[54]];
    const [own,foe,room]=x.slice(57);
    // shared slot summaries preserve partner exchange symmetry
    return [...x,focus*overkill,focus*earlyKos,guard*risk,swap*(risk-taken),friendly*guard,
        friendly*swap,hit*exposed,fast*risk,safe*taken,tera*saved,tera*earlyKos,
        (own-foe)*kos,room*fast,(1-own)*friendly,(1-foe)*swap,hit*x[14],saved*x[34]];
}

function dot(a,b) {
    let sum=0;
    for (let i=0;i<a.length;i++) sum+=a[i]*b[i];
    return sum;
}

function tokens(x) {
    // move pressure partner safety target pressure and support
    return [[0,7,8,33,35,37,39,50,54,68,69,70],
        [1,2,21,23,25,27,29,31,45,47,64,65],
        [5,41,43,49,50,51,52,53,54,55,62,63],
        [3,4,6,15,17,19,22,26,30,32,71,72]]
        .map((indices,i)=>[...indices.map(j=>x[j]),...Array.from({length:4},(_,j)=>Number(i===j))]);
}

function score(net,x) {
    const groups=tokens(x);
    const state=[1,x[57],x[58],x[59],x[60],x[61],x[25],x[31]];
    const query=net.query.map(w=>dot(w,state));
    const keys=groups.map(g=>net.key.map(w=>dot(w,g)));
    const logits=keys.map(k=>dot(k,query)/2);
    const peak=Math.max(...logits);
    const weights=logits.map(l=>Math.exp(l-peak));
    const total=weights.reduce((a,b)=>a+b,0);
    const attention=weights.map(v=>v/total);
    const values=groups.map(g=>dot(net.value,g));
    const pooled=dot(attention,values);
    return {value:pooled+dot(net.linear,x),x,state,groups,keys,query,attention,pooled,values};
}

function add(w,x,factor) {
    for (let k=0;k<w.length;k++) w[k]+=factor*x[k];
}

function update(net,r,step) {
    add(net.linear,r.x,step);
    for (const [i,g] of r.groups.entries()) {
        const weighted=step*r.attention[i];
        add(net.value,g,weighted);
        const slope=weighted*(r.values[i]-r.pooled)/2;
        for (let k=0;k<r.query.length;k++) {
            add(net.key[k],g,slope*r.query[k]);
            add(net.query[k],r.state,slope*r.keys[i][k]);
        }
    }
}

function normalize(norm,x) {
    return related(x).map((v,i)=>Math.max(-3,Math.min(3,(v-norm.center[i])*norm.scale[i])));
}

function trainAttention(rows,random) {
    const inputs=rows.flatMap(r=>r.actions.map(related));
    const center=inputs[0].map((_,i)=>mean(inputs.map(x=>x[i])));
    const scale=center.map((m,i)=>1/Math.max(0.15,Math.sqrt(mean(inputs.map(x=>(x[i]-m)**2)))));
    const norm={center,scale};
    const weights=n=>Array.from({length:n},()=>0.25*(random()-0.5));
    const net={query:Array.from({length:4},()=>weights(8)),key:Array.from({length:4},()=>weights(16)),
        value:weights(16),linear:center.map(()=>0)};
    const pairs=rows.map(r=>({...r,inputs:r.actions.map(x=>normalize(norm,x))}));
    for (let epoch=0;epoch<16;epoch++) {
        for (const pair of shuffled(pairs,random)) {
            const [a,b]=pair.inputs.map(x=>score(net,x));
            const target=pair.label.repeat;
            const gap=b.value-a.value;
            const difficult=gap*target<=0;
            const loss=target-gap+0.08*(Math.sign(target)-Math.tanh(5*gap));
            const step=0.001*pair.weight*(difficult?1.25:1)*Math.max(-1,Math.min(1,loss))/(1+epoch/5);
            update(net,b,step);
            update(net,a,-step);
        }
    }
    return {net,norm};
}

function balanced(rows) {
    const groups=Object.groupBy(rows,r=>r.kind+'/'+Number(Math.abs(r.label.repeat)>=0.25));
    const average=rows.length/Object.keys(groups).length;
    return rows.map(row=>{
        const strength=Math.abs(row.label.repeat);
        const group=groups[row.kind+'/'+Number(strength>=0.25)];
        const reliability=strength/(strength+row.uncertainty);
        const weight=Math.min(2,Math.sqrt(average/group.length))*reliability;
        return {actions:row.actions,weight,label:{first:row.label.first,repeat:row.label.repeat,confirmed:true}};
    });
}

function fit(rows,mode,seed) {
    if (!modes.includes(mode)) throw Error('unknown action model');
    const random=randomFor(seed);
    const pairs=shuffled(balanced(rows),random);
    if (mode==='attention') return {mode,seed,...trainAttention(pairs,random)};
    const examples=pairs.map(p=>mode==='existing'?p:{actions:p.actions.map(related),
        label:{...p.label,repeat:p.label.repeat*Math.min(1,p.weight)}});
    const warm=train(examples,'curriculum');
    if (mode==='existing') return {mode,seed,model:warm};
    const negatives=examples.filter((r,i)=>pairs[i].weight>0.5 && compare(warm,r).gap*r.label.repeat<=0);
    return {mode,seed,model:train([...examples,...negatives],'curriculum')};
}

function predict(model,actions) {
    if (model.mode==='attention') {
        const [a,b]=actions.map(x=>score(model.net,normalize(model.norm,x)).value);
        return b-a;
    }
    return compare(model.model,{actions:model.mode==='relations'?actions.map(related):actions}).gap;
}

module.exports={modes,seeds,related,fit,predict,score,update,balanced};

