'use strict';

const {verified}=require('./native');
const {root}=require('./correction_data');
const {hashFile}=require('../tools/tactical_teacher_smoke');
const {publish}=require('../tools/entity_trial');

function random(seed) {
    return ()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296);
}

function network(width,size,seed) {
    const rand=random(seed);
    const hidden=Array.from({length:size},()=>Array.from({length:width},()=>0.4*(rand()-0.5)));
    return {hidden,output:Array(size).fill(0)};
}

function dot(a,b) {
    let v=0;
    for (let i=0;i<a.length;i++) v+=a[i]*b[i];
    return v;
}

function apply(net,x) {
    const h=net.hidden.map(w=>Math.tanh(dot(w,x)));
    return {x,h,value:dot(net.output,h)};
}

function update(net,tape,step) {
    for (let i=0;i<tape.h.length;i++) {
        const h=tape.h[i],w=net.hidden[i];
        const grad=step*net.output[i]*(1-h*h);
        for (let k=0;k<w.length;k++) w[k]+=grad*tape.x[k];
        net.output[i]+=step*h;
    }
}

function normalizer(rows,key) {
    const mean=rows[0][key].map(()=>0),scale=mean.slice();
    for (const row of rows) for (let j=0;j<mean.length;j++) mean[j]+=row[key][j]/rows.length;
    for (const row of rows) for (let j=0;j<mean.length;j++) scale[j]+=(row[key][j]-mean[j])**2/rows.length;
    return {mean,scale:scale.map(x=>1/Math.max(0.1,Math.sqrt(x)))};
}

function normalized(norm,x) {
    return [1,...x.map((v,i)=>Math.max(-3,Math.min(3,(v-norm.mean[i])*norm.scale[i])))];
}

function gateFit(rows,key) {
    const norm=normalizer(rows,key);
    const samples=rows.map(r=>({x:normalized(norm,r[key]),y:Number(r.y>0)}));
    const net=network(samples[0].x.length,12,511);
    for (let epoch=0;epoch<12;epoch++) for (const {x,y} of samples) {
        const tape=apply(net,x);
        const error=y-1/(1+Math.exp(-tape.value));
        update(net,tape,error*0.012/(1+epoch/4));
    }
    return {norm,net};
}

function probability(gate,x) {
    return 1/(1+Math.exp(-apply(gate.net,normalized(gate.norm,x)).value));
}

function probe(gate,test,key) {
    const rows=test.map(r=>({p:probability(gate,r[key]),y:Number(r.y>0)}));
    let pairs=0,wins=0;
    for (const a of rows) if (a.y) for (const b of rows) if (!b.y) {
        pairs++;
        wins+=Number(a.p>b.p)+0.5*Number(a.p===b.p);
    }
    return {auc:wins/pairs,brier:rows.reduce((s,r)=>s+(r.p-r.y)**2,0)/rows.length};
}

function train(rows) {
    const net=network(rows[0].x[0].length,20,513);
    const gate=gateFit(rows,'gate');
    const rand=random(514);
    const sample=rows.slice();
    for (let epoch=0;epoch<16;epoch++) {
        for (let i=sample.length-1;i>0;i--) {
            const j=Math.floor(rand()*(i+1));
            [sample[i],sample[j]]=[sample[j],sample[i]];
        }
        for (const r of sample) {
            const tapes=r.x.map(x=>apply(net,x));
            const confidence=r.y?Math.min(1,0.35+3*(r.scores[r.y]-r.scores[0])):1.5;
            const rate=0.005*confidence/((1+epoch/5)*(r.x.length-1));
            let original=0;
            for (let j=1;j<tapes.length;j++) {
                // score differences remove the shared value of the current board
                const gap=r.scores[j]-r.scores[0];
                const target=r.y?gap:Math.min(gap,0);
                const error=target-(tapes[j].value-tapes[0].value);
                const step=rate*error*(j===r.y?2:1);
                update(net,tapes[j],step);
                original-=step;
            }
            update(net,tapes[0],original);
        }
    }
    return {net,gate};
}

function select(model,x,gate,gated) {
    const confidence=gated?probability(model.gate,gate):1;
    if (confidence<0.65) return 0;
    const scores=x.map(v=>apply(model.net,v).value);
    let best=0;
    // a zero correction leaves the original draw and random stream intact
    for (let j=1;j<scores.length;j++) if (scores[j]>scores[best] &&
        (scores[j]-scores[0])*confidence>0.065) best=j;
    return best;
}

function review(model,rows,gated) {
    let changed=0,tp=0,exact=0,kept=0,switched=0,opportunities=0,regret=0;
    for (const r of rows) {
        const prediction=select(model,r.x,r.gate,gated);
        if (r.y) opportunities++;
        if (prediction) {
            changed++;
            if (r.y) tp++;
            if (r.y===prediction) exact++;
        } else if (!r.y) kept++;
        if (!r.y && !r.switches[0] && r.switches[prediction]) switched++;
        regret+=r.scores[prediction]-r.scores[0];
    }
    const unchanged=rows.length-opportunities;
    return {eligible:rows.length,opportunities,changed,precision:tp/(changed||1),recall:tp/opportunities,
        exact:exact/opportunities,preserved:kept/unchanged,extraSwitches:switched,meanGain:regret/rows.length};
}

async function main() {
    const {id}=await verified(root+'/data.json');
    const rows=[],test=[];
    const report={};
    for (let b=0;b<=10;b++) {
        for (let i=0;i<3;i++) {
            const part=await verified(root+'/block_'+b+'_'+i+'.json');
            (b?rows:test).push(...part.rows);
        }
        if (b!==2&&b!==10) continue;
        const model=train(rows);
        const metrics={count:rows.length,embedding:probe(gateFit(rows,'embedding'),test,'embedding'),
            mechanics:probe(model.gate,test,'gate'),gated:review(model,test,true),ungated:review(model,test,false)};
        console.log(b,metrics);
        await publish(root+'/model'+b+'.json',{id,model,metrics,source:await hashFile(__filename)});
        report[b]=metrics;
    }
    await publish(root+'/evaluation.json',{id,report,repeat:test.filter(r=>r.repeat).length,
        alternate:test.filter(r=>r.alternate).length,eligible:test.length});
}
if (require.main===module) main().catch(e=>{console.error(e);process.exitCode=1;});
module.exports={select,network,review,train,probe,gateFit};
