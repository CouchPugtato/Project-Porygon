'use strict';

const fs=require('node:fs/promises');
const {models}=require('./search_data');
const {verified}=require('./native');
const {headToHead}=require('./native_audit');
const {settings,start}=require('./forecast_player');
const live=require('./live_search');
const {prior}=require('./rollout_world');
const {resources,parallel}=require('./scheduler');
const {acquireRunLock,inferenceSeed}=require('../tools/counterfactual_rollout');
const {hashFile}=require('../tools/tactical_teacher_smoke');
const {resume}=require('../tools/entity_scale');
const {publish,digest}=require('../tools/entity_trial');

const audit=require('./belief_audit');
const plans={
    ...Object.fromEntries([4,8,16].map((rollouts,i)=>['belief'+rollouts,
        {id:533+i,count:44,rollouts,approximate:true,seed:533,opponents:['screen']} ])),
    smoke:{id:524,count:4,rollouts:8,opponents:['tactical']},
    screen:{id:525,count:48,rollouts:0},
    confirm:{id:529,count:128,rollouts:0},
    eight:{id:526,count:48,rollouts:8},
    sixteen:{id:527,count:48,rollouts:16},
    thirtytwo:{id:528,count:48,rollouts:32}
};
const directory=id=>'models/diagnostics/run_0'+id+'_live_search';
const limits={width:2,decisionMs:6500,rebuildMs:225,gameMs:27000};

function profile(rows) {
    const records=rows.flatMap(r=>r.records);
    const eligible=records.filter(r=>r.eligible);
    const times=records.map(r=>r.ms).sort((a,b)=>a-b);
    const completed=eligible.filter(r=>['rollout','screen'].includes(r.reason));
    const ready=r=>r.reference===undefined?r.worlds>=2:r.worlds>=4&&r.update.effective>=3;
    const count=filter=>eligible.filter(filter).length;
    const reasons={},failures={};
    for (const r of eligible) {
        reasons[r.reason]=(reasons[r.reason]??0)+1;
        if (r.reason==='insufficient worlds') {
            const issue=Object.keys(r.update.reasons).sort((a,b)=>r.update.reasons[b]-r.update.reasons[a])[0]??'empty';
            failures[issue]=(failures[issue]??0)+1;
        }
    }
    const seconds=times.reduce((a,b)=>a+b,0)/1000;
    const rollouts=records.reduce((n,r)=>n+r.rollouts,0);
    return {games:rows.length,decisions:records.length,eligible:eligible.length,completed:completed.length,
        coverage:completed.length/Math.max(1,eligible.length),changed:count(r=>r.changed),
        overrides:count(r=>r.reference!==undefined&&r.choice!==undefined&&r.choice!==r.reference),
        reconstructed:count(ready),beyondOpening:count(r=>r.turn>1),
        laterReconstructed:count(r=>r.turn>1&&ready(r)),laterCompleted:completed.filter(r=>r.turn>1).length,
        maxCommands:Math.max(...records.map(r=>r.native)),reasons,failures,rollouts,
        disclosures:rows.reduce((n,r)=>n+r.confirmed,0),seconds,rolloutsPerSecond:seconds?rollouts/seconds:0,
        meanMs:1000*seconds/records.length,p95Ms:times[Math.ceil(times.length*0.95)-1],maxMs:times.at(-1),
        gameSeconds:rows.reduce((n,r)=>n+r.seconds,0)/rows.length};
}

function reliable(summary) {
    return summary.eligible>=12 && summary.coverage>=0.8 && summary.beyondOpening>=6 &&
        summary.laterCompleted/summary.beyondOpening>=0.8 && summary.maxCommands>256;
}

function finalist(reports) {
    const candidates=reports.filter(r=>r.reliable && r.scores.screen.score>0.5);
    if (!candidates.length) throw Error('no reliable search outperformed the screen');
    candidates.sort((a,b)=>b.scores.screen.score-a.scores.screen.score || a.plan.rollouts-b.plan.rollouts);
    return candidates[0].plan.rollouts;
}

async function confirmation() {
    const reports=[];
    for (const n of [4,8,16]) {
        const plan=plans['belief'+n];
        const report=await verified(directory(plan.id)+'/report.json');
        if (digest(report.plan)!==digest(plan) || report.scores.screen.games!==3*plan.count)
            throw Error('incomplete search comparison');
        reports.push(report);
    }
    return {id:536,count:64,rollouts:finalist(reports),approximate:true,seed:536,
        opponents:['screen','random','tactical','parent','teacher'],sources:reports.map(r=>r.id)};
}

async function run(name) {
    const plan=name==='beliefConfirm'?await confirmation():plans[name];
    if (!plan) throw Error('unknown live trial');
    if (plan.approximate) {
        const report=await verified(audit.dir+'/report.json');
        if (!report.result.passed || digest(report.hashes)!==digest(await audit.signature()))
            throw Error('missing current reconstruction audit');
    } else if (plan.rollouts && name!=='smoke') {
        const smoke=await verified(directory(plans.smoke.id)+'/report.json');
        if (!smoke.reliable) throw Error('live reconstruction coverage below threshold');
    }
    const dir=directory(plan.id),startTime=Date.now();
    await fs.mkdir(dir,{recursive:true});
    const lock=await acquireRunLock(dir);
    try {
        const parents=await models(),data=await settings(),pool=await prior();
        const {model}=await verified('models/diagnostics/run_0511_corrections/model2.json');
        const hashes=await Promise.all([__filename,live.executable,...['./live_search','./live_worlds','./expanded_actions',
            './rollout_pair','./correction_model','./correction_features','../tools/planner_beliefs','../tools/opening_world',
            '../tools/position_simulator','../external/pokemon-showdown/dist/sim/battle'].map(f=>require.resolve(f))].map(hashFile));
        if (plan.approximate) hashes.push(...await audit.signature());
        const id=digest([plan,limits,parents,data.id,pool.hash,hashes,model]);
        const opponents=plan.opponents??['random','tactical','parent','teacher'];
        const jobs=opponents.flatMap(opponent=>parents.map((_,i)=>({opponent,i})));
        const gate=await resources({...require('./trial.json'),gpus:[]});
        const results=await parallel(jobs,plan.rollouts && name!=='beliefConfirm'?1:2,gate,startTime+7200000,async(job,lane)=>{
            const {opponent,i}=job;
            const direct=['parent','teacher','screen'].includes(opponent);
            const path=dir+'/'+opponent+'_'+i+'.json';
            const state=await resume(path,digest([id,job]),{games:[]});
            if (state.games.length===plan.count) return state.games;
            const config={...limits,approximate:plan.approximate,rollouts:plan.rollouts,check:lane.check};
            const agent=await live.start(parents[i],data,pool,model,config);
            let other;
            try {
                if (opponent==='screen') other=await live.start(parents[i],data,pool,model,{...limits,rollouts:0});
                else if (direct) other=await start(parents[i],opponent==='teacher'?'defense':'raw',data);
                for (let n=state.games.length;n<plan.count;n++) {
                    await lane.check();
                    const seed=(plan.seed??(plan.rollouts && name!=='smoke'?525:plan.id))*1000000+i*100000+(direct?50000:0);
                    const index=direct?Math.floor(n/2):n,reverse=direct?n%2:0;
                    // independent search randomness without access to team generation seeds
                    config.seed=inferenceSeed(84051,i*100+n,2);
                    const before=performance.now();
                    const game=await (reverse?other:agent).game(0,null,'native',seed,index,
                        direct?'historical':opponent,reverse?agent:other);
                    state.games.push({lane:i,index,reverse,score:(1+game.result.reward*(reverse?-1:1))/2,
                        confirmed:game.choice_rejections.length,records:agent.records,seconds:(performance.now()-before)/1000});
                    if (plan.rollouts || (n+1)%4===0) await publish(path,state);
                }
                console.log(name,opponent,i,state.games.length,'games',Math.round((Date.now()-startTime)/1000)+'s');
                return state.games;
            } finally {await Promise.all([agent.close(),other?.close()]);}
        });
        const stats=profile(results.flat());
        const scores={};
        if (name!=='smoke') for (const opponent of opponents) {
            const rows=results.filter((_,i)=>jobs[i].opponent===opponent).flat();
            if (['parent','teacher','screen'].includes(opponent)) scores[opponent]=headToHead(rows);
            else {
                const pairs=[];
                for (let i=0;i<rows.length;i+=2) pairs.push((rows[i].score+rows[i+1].score)/2);
                const score=pairs.reduce((a,b)=>a+b)/pairs.length;
                const margin=2*Math.sqrt(pairs.reduce((s,v)=>s+(v-score)**2,0)/(pairs.length*(pairs.length-1)));
                scores[opponent]={games:rows.length,score,wins:rows.filter(r=>r.score===1).length,
                    draws:rows.filter(r=>r.score===0.5).length,approximate95:[Math.max(0,score-margin),Math.min(1,score+margin)]};
            }
        }
        const report={id,plan,limits,stats,reliable:!!plan.rollouts&&reliable(stats),scores};
        await publish(dir+'/report.json',report);
        console.log(stats,scores);
    } finally {await lock.release();}
}
if (require.main===module) run(process.argv[2]).catch(e=>{console.error(e.stack.slice(0,750));process.exitCode=1;});
module.exports={profile,reliable,finalist};

