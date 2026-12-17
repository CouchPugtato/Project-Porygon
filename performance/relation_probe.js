'use strict';

const {load,root}=require('./relation_data');
const {verified}=require('./native');
const {select}=require('./correction_model');
const {publish}=require('../tools/entity_trial');

function auc(samples) {
    const yes=samples.filter(s=>s.y),no=samples.filter(s=>!s.y);
    if (!yes.length||!no.length) return null;
    let sum=0;
    for (const a of yes) for (const b of no) sum+=a.p>b.p?1:a.p===b.p?0.5:0;
    return sum/(yes.length*no.length);
}

function probe(train,test,get) {
    const width=get(train[0]).length;
    const mu=new Float64Array(width),sd=new Float64Array(width);
    for (const r of train) {
        const x=get(r);
        for (let j=0;j<width;j++) {mu[j]+=x[j]/train.length;sd[j]+=x[j]*x[j]/train.length;}
    }
    const encode=r=>{
        const x=get(r);
        const v=new Float64Array(width+1);
        for (let j=0;j<width;j++) v[j]=(x[j]-mu[j])/Math.sqrt(Math.max(0,sd[j]-mu[j]**2)+0.01);
        v[width]=1;
        return {x:v,y:[...r.probes,Number(r.y>0)]};
    };
    const fit=train.map(encode),hold=test.map(encode);
    return ['damage','knockout','speed','effective','intervention'].map((label,k)=>{
        const w=new Float64Array(width+1);
        const score=x=>{
            let v=0;
            for (let j=0;j<=width;j++) v+=x[j]*w[j];
            return v;
        };
        for (let epoch=0;epoch<12;epoch++) for (const {x,y} of fit) {
            const step=(y[k]-1/(1+Math.exp(-score(x))))*0.003/(1+epoch);
            for (let j=0;j<=width;j++) w[j]+=step*x[j];
        }
        return [label,auc(hold.map(r=>({p:score(r.x),y:r.y[k]})))];
    });
}

function errors(rows,model) {
    const groups={};
    for (const r of rows) {
        const j=select(model,r.candidates.map(c=>c.x),r.gate,true);
        for (const group of ['all',r.turn<=3?'opening':r.turn<=7?'middle':'late',r.y?r.candidates[r.y].kind:'keep']) {
            const g=groups[group]??={n:0,wrong:0,regret:0};
            g.n++;
            g.wrong+=Number(j!==r.y);
            g.regret+=r.scores[r.y]-r.scores[j];
        }
    }
    for (const g of Object.values(groups)) {g.error=g.wrong/g.n;g.regret/=g.n;}
    return groups;
}

async function main() {
    const train=[],hold=[];
    for (let b=0;b<=10;b++) for (let lane=0;lane<3;lane++) (b?train:hold).push(...await load(b,lane));
    const names=['input','block1','block2','readout','memory','mechanics'];
    const probes={};
    for (const [i,name] of names.entries()) {
        const result=probe(train,hold,r=>i===5?r.gate:r.layers[i]);
        probes[name]=Object.fromEntries(result);
    }
    const errorsBySize={};
    for (const b of [2,10]) {
        const {model}=await verified('models/diagnostics/run_0511_corrections/model'+b+'.json');
        const subset=train.slice(0,b===2?723:train.length);
        errorsBySize[b]={train:errors(subset,model),hold:errors(hold,model)};
        console.log(b,errorsBySize[b].train.all,errorsBySize[b].hold);
    }
    console.table(probes);
    await publish(root+'/probes.json',{probes,errorsBySize});
}
if (require.main===module) main().catch(e=>{console.error(e);process.exitCode=1;});
module.exports={auc,probe,errors};
