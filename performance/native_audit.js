'use strict';

const fs=require('node:fs/promises');
const path=require('node:path');
const {Resident}=require('./resident');
const {root,benchmark,rosters,frozen}=require('./decisions');
const {dir:league,executable}=require('./native_league');
const {evaluate,verified}=require('./native');
const {analyze}=require('./decision_report');
const {parallel,resources}=require('./scheduler');
const {hashFile}=require('../tools/tactical_teacher_smoke');
const {acquireRunLock}=require('../tools/counterfactual_rollout');
const {resume}=require('../tools/entity_scale');
const {digest,publish}=require('../tools/entity_trial');

const dir=path.join(root,'run_0490_native_confirmation');

function headToHead(rows) {
    const groups=new Map();
    let wins=0,draws=0,disclosures=0;
    for (const {lane,index,reverse,score,confirmed} of rows) {
        const key=lane+'/'+Math.floor(index/2);
        const group=groups.get(key)??new Map();
        const seat=(index%2)+2*Number(reverse);
        if (group.has(seat) || ![0,0.5,1].includes(score)) throw Error('invalid head to head');
        group.set(seat,score);
        groups.set(key,group);
        wins+=score===1;
        draws+=score===0.5;
        disclosures+=confirmed;
    }
    const n=groups.size;
    if (n<32 || rows.length!==4*n) throw Error('missing team swaps');
    const score=(wins+draws/2)/rows.length;
    let variance=0;
    for (const group of groups.values()) {
        const points=[...group.values()].reduce((a,b)=>a+b,0)/4;
        variance+=(points-score)**2;
    }
    const margin=2.04*Math.sqrt(variance/(n*(n-1)));
    return {games:rows.length,teamPairs:n,wins,draws,disclosures,score,
        approximate95:[Math.max(0,score-margin),Math.min(1,score+margin)]};
}

async function direct(champion,candidate,deadline) {
    const id=digest([champion,candidate,await hashFile(executable),await hashFile(__filename),
        await hashFile(require.resolve('./resident'))]);
    const shards=await parallel(candidate.models,3,await resources(require('./trial.json')),deadline,
        async(model,lane)=>{
            const i=lane.index;
            const file=path.join(dir,'direct_'+i+'.json');
            const state=await resume(file,digest([id,i]),{games:[]});
            const old=champion.models[i];
            if (old.seed!==model.seed || await hashFile(old.checkpoint)!==old.sha256 ||
                await hashFile(model.checkpoint)!==model.sha256) throw Error('changed head to head pair');
            const workers=[model,old].map(m=>new Resident(m,1,'cpu',null,{executable,mixInference:true}));
            try {
                await Promise.all(workers.map(w=>w.receive(-1,'ready')));
                for (let n=state.games.length;n<128;n++) {
                    await lane.check();
                    const index=Math.floor(n/2),reverse=n%2;
                    const game=await workers[reverse].game(0,null,'native',449000000+i*100000,index,
                        'historical',workers[1-reverse]);
                    const score=(1+game.result.reward*(reverse?-1:1))/2;
                    state.games.push({lane:i,index,reverse,score,confirmed:game.choice_rejections.length});
                    if ((n+1)%8===0) await publish(file,state);
                }
            } finally {await Promise.all(workers.map(w=>w.close()));}
            return state.games;
        });
    return headToHead(shards.flat());
}

function verdict(champion,challenger,native,controlled,direct) {
    const candidate=challenger.name;
    const random=native[candidate+'/random'], tactical=native[candidate+'/tactical'];
    const gates={
        random:random.score>=0.8 && random.gain>=-0.04,
        tactical:tactical.score>=0.5 && tactical.approximate95[0]>0,
        direct:direct.score>=0.55 && direct.approximate95[0]>0.5,
        controlled:controlled[candidate+'/random'].gain>=-0.04 && controlled[candidate+'/tactical'].gain>=-0.04
    };
    return {gates,retained:Object.values(gates).every(Boolean)?challenger:champion,
        targets:{controlledRandom:controlled[candidate+'/random'].score>=0.90,
            controlledTactical:controlled[candidate+'/tactical'].score>=0.55}};
}

async function main() {
    const {profiles:[champion],challenger}=await verified(path.join(league,'selection.json'));
    const profiles=[champion,challenger];
    const deadline=Date.now()+7200000;
    await fs.mkdir(dir,{recursive:true});
    const lock=await acquireRunLock(dir);
    try {
        const result=await direct(champion,challenger,deadline);
        console.log('direct',result);
        const native=await evaluate(path.join(dir,'native'),executable,profiles,349000000,128,deadline);
        const control=path.join(dir,'controlled');
        const {plan}=await frozen();
        await benchmark(control,executable,await rosters(plan,49001),profiles,549000000,64,deadline);
        const controlled=await analyze(control);
        const decision=verdict(champion,challenger,native,controlled,result);
        const audit={champion,challenger,direct:result,native,controlled,...decision};
        await publish(path.join(dir,'audit.json'),audit);
        console.log('retained',decision.retained.name,decision.gates);
    } finally {await lock.release();}
}
if (require.main===module) main().catch(e=>{console.error(e);process.exitCode=1;});
module.exports={verdict,headToHead};

