'use strict';

const fs=require('node:fs/promises');
const os=require('node:os');
const {start}=require('./live_search');
const {verified}=require('./native');
const {profile,reliable}=require('./live_trial');
const {resources,parallel}=require('./scheduler');
const {battleCapacity,interruption}=require('./intervention_trial');
const {schedule,opponentFor,configure,evaluate}=require('./decision_suite');
const {reviewer}=require('./depth_review');
const {root}=require('./decision_audit');
const {validate}=require('./belief_audit');
const {freeze}=require('./matched_scale');
const {inputs}=require('./curve_live');
const {acquireRunLock}=require('../tools/counterfactual_rollout');
const {publish,digest}=require('../tools/entity_trial');
const {resume}=require('../tools/entity_scale');
const {hashFile}=require('../tools/tactical_teacher_smoke');

const dir='models/diagnostics/run_0574_review';
const variants=[
    {width:5,samples:4,limit:3},
    {width:8,samples:4,limit:3},
    {width:8,samples:8,limit:2},
];
const path=(attempt,stage,opponent)=>dir+'/'+attempt+'_'+stage+'_'+opponent;

function brief(records) {
    return records.map(({ms,turn,reason,eligible,worlds,native,rollouts,reference,choice,review,update,changed})=>
        ({ms,turn,reason,eligible,worlds,native,rollouts,reference,choice,review,update:{effective:update?.effective},changed}));
}

function assess(games,stage,opponent,attempt) {
    const score=evaluate(games,stage,opponent,attempt);
    const stats=profile(games);
    const control=games.every(g=>g.control.length)?profile(games.map(g=>({...g,records:g.control}))):null;
    const reviews=games.flatMap(g=>g.records.map(r=>r.review).filter(Boolean));
    const changed=reviews.filter(r=>r.reason==='changed').length;
    const reasons=Object.fromEntries(Object.entries(Object.groupBy(reviews,r=>r.reason)).map(([k,v])=>[k,v.length]));
    const clean=r=>reliable(r)&&!r.reasons.deadline&&!r.reasons['invalid branch']&&r.p95Ms<1500;
    const valid=clean(stats)&&(!control||clean(control))&&changed>0&&games.some(g=>g.checked);
    const advance=valid&&(stage==='screen'?score.score>0.5:stage==='confirm'&&score.clearedDirect);
    return {stats,control,score,changed,reasons,valid,advance};
}

async function run(attempt,stage,opponent='champion') {
    const draws=schedule(stage,opponent,attempt);
    const qualification=await verified(root+'/confirmation/agreement.json');
    if (!qualification.qualified) throw Error('independent reference has not qualified');
    const ctx=opponent==='challenger572'?await require('./advice_trial').setup():await inputs(true);
    const files=await Promise.all([__filename,...['./decision_suite','./depth_review','./decision_audit',
        './weighted_search','./live_search','./forecast_player','./defense_match'].map(k=>require.resolve(k))].map(hashFile));
    const plan={variants,files,reference:digest(qualification),champion:ctx.manifest.reference??ctx.manifest.source.reference};
    const target=path(attempt,stage,opponent);
    const id=digest([plan,ctx.id,draws]);
    await fs.mkdir(target,{recursive:true});
    const lock=await acquireRunLock(dir);
    try {
        await freeze(dir+'/plan.json',plan);
        if (stage!=='screen') {
            const prior=stage==='confirm'?'screen':'confirm';
            const report=await verified(path(attempt,prior,'champion')+'/report.json');
            if (!report.advance||report.protocol!==digest(plan)) throw Error('previous stage did not qualify');
        }
        const gate=await resources(require('./trial.json'));
        const begin=Date.now(),deadline=begin+6900000;
        const check=async()=>{
            await battleCapacity(gate.gate,deadline);
            if (os.freemem()<4*1024**3) throw Error('insufficient available memory');
        };
        const games=[];
        let computed=0;
        const jobs=Array.from({length:Math.ceil(draws.length/24)},(_,k)=>k);
        await parallel(jobs,2,gate,deadline,async(k,lane)=>{
            const batch=draws.slice(24*k,24*k+24);
            for (let i=0;i<3;i++) {
                const group=batch.filter(d=>d.lane===i);
                const file=target+'/'+k+'_'+i+'.json';
                const state=await resume(file,digest([id,k,i]),{games:[]});
                while (state.games.length<group.length) {
                    await lane.check();
                    const config={...ctx.config,check},control={...ctx.config,check};
                    const agent=await start(ctx.parents[i],ctx.data,ctx.pool,ctx.model,config);
                    let other;
                    try {
                        other=await opponentFor(ctx,opponent,i,control);
                        for (let j=state.games.length;j<group.length;j++) {
                            await check();
                            const draw=group[j];
                            config.seed=draw.search;
                            config.review=reviewer(ctx.pool,variants[attempt]);
                            configure(ctx,control,draw);
                            let checked=0;
                            config.audit=k===0&&j<2?(view,worlds,cmd)=>{
                                for (const world of worlds) {validate(view,world,cmd);checked++;}
                            }:undefined;
                            const now=performance.now();
                            const match=await (draw.reverse?other:agent).game(0,null,'native',draw.seed,draw.index,
                                other?'historical':opponent,draw.reverse?agent:other);
                            const score=(1+match.result.reward*(draw.reverse?-1:1))/2;
                            state.games.push({...draw,checked,seconds:(performance.now()-now)/1000,score,
                                confirmed:match.choice_rejections.length,records:brief(agent.records),control:brief(other?.records??[])});
                            computed++;
                            await publish(file,state);
                        }
                    } catch(e) {
                        if (!e.message.includes(interruption)) throw e;
                    } finally {await Promise.all([agent.close(),other?.close()]);}
                }
                games.push(...state.games);
                if (games.length%24===0||games.length===draws.length) {
                    const elapsed=(Date.now()-begin)/1000;
                    console.log(games.length+'/'+draws.length,'elapsed',Math.round(elapsed)+'s','eta',
                        computed?Math.round(elapsed*(draws.length-games.length)/computed)+'s':'pending');
                }
            }
        });
        games.sort((a,b)=>a.index-b.index||a.reverse-b.reverse||a.lane-b.lane);
        const report={id,protocol:digest(plan),attempt,stage,opponent,...assess(games,stage,opponent,attempt)};
        await freeze(target+'/report.json',report);
        console.log(report.score,report.changed,report.reasons,report.stats.p95Ms,report.valid,report.advance);
    } finally {await lock.release();}
}
if (require.main===module) run(Number(process.argv[2]),process.argv[3],process.argv[4]).catch(e=>{
    console.error(e.stack.slice(0,1500));process.exitCode=1;
});
module.exports={assess,variants};
