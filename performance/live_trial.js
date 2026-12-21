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
const strategies=['value','responses','adaptive','extended'];
const trial=require('./intervention_trial');
const plans={
    ...trial.plans,
    ...Object.fromEntries([4,8].map((rollouts,i)=>['preference'+rollouts,{id:551+i,count:44,seed:551,
        rollouts,approximate:true,strategy:'responses',responses:true,learned:true,opponents:['strategy']} ])),
    ...Object.fromEntries(strategies.map((name,i)=>[name,{id:541+i,count:44,seed:541,
        rollouts:i<2?4:8,approximate:true,strategy:name,responses:i>=1,adaptive:i>=2,extend:i>=3,opponents:['current']} ])),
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
    const completed=eligible.filter(r=>['rollout','screen','agreement retained'].includes(r.reason));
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
        suggestions:count(r=>r.preference?.override),preferenceChanges:count(r=>r.preferenceChanged),
        extensions:eligible.reduce((s,r)=>s+(r.extensions??0),0),cacheHits:eligible.reduce((s,r)=>s+(r.cacheHits??0),0),
        variedReplies:eligible.some(r=>r.replies?.some(reply=>reply==null))?null:count(r=>new Set(r.replies).size>1),extraBudget:count(r=>r.rollouts>4),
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

async function selectStrategy() {
    const candidates=[];
    const evaluator=await verified(require('./strategy_value').output);
    // development games preceded the reply reporting change
    const first=await verified(directory(plans.value.id)+'/report.json');
    const source=await verified((first.auditDirectory??'models/diagnostics/run_0540_belief_audit')+'/report.json');
    if (!source.result.passed) throw Error('development reconstruction audit failed');
    const signature=digest(source.hashes);
    for (const name of strategies) {
        const plan=plans[name];
        const r=await verified(directory(plan.id)+'/report.json');
        if (digest(r.plan)!==digest(plan) || r.evaluator!==digest(evaluator) || r.audit!==signature ||
            r.scores.current.games!==plan.count*3) throw Error('incompatible search comparison');
        if (r.reliable && !r.stats.reasons['invalid branch'] && r.stats.p95Ms<=1500) candidates.push(r);
    }
    candidates.sort((a,b)=>b.scores.current.score-a.scores.current.score || a.stats.meanMs-b.stats.meanMs);
    if (!candidates.length) throw Error('no reliable search configuration');
    return {...candidates[0].plan,id:545,count:64,seed:545,currentCount:128,
        opponents:['current','random','tactical','teacher','parent','screen'],sources:candidates.map(r=>r.id)};
}

function pairedEvidence(rows) {
    const groups=new Map();
    for (const r of rows) {
        const key=r.lane+'/'+Math.floor(r.index/2);
        groups.set(key,(groups.get(key)??0)+2*r.score-1);
    }
    let probabilities=new Map([[0,1]]),observed=0,wins=0,ties=0;
    for (const gap of groups.values()) {
        observed+=gap;
        wins+=Number(gap>0);
        ties+=Number(!gap);
        const next=new Map();
        for (const [v,p] of probabilities) for (const x of [v-gap,v+gap]) next.set(x,(next.get(x)??0)+p/2);
        probabilities=next;
    }
    let p=0;
    for (const [v,prob] of probabilities) if (Math.abs(v)>=Math.abs(observed)) p+=prob;
    return {wins,ties,losses:groups.size-wins-ties,twoSided:p};
}

async function preferenceFinalist() {
    const candidates=[];
    const signature=digest(await audit.signature());
    for (const n of [4,8]) {
        const plan=plans['preference'+n];
        const r=await verified(directory(plan.id)+'/report.json');
        if (digest(plan)!==digest(r.plan) || r.audit!==signature || r.scores.strategy.games!==3*plan.count)
            throw Error('incompatible preference comparison');
        if (r.reliable && r.stats.preferenceChanges && !r.stats.reasons['invalid branch'] &&
            r.stats.p95Ms<1500) candidates.push(r);
    }
    candidates.sort((a,b)=>b.scores.strategy.score-a.scores.strategy.score || a.plan.rollouts-b.plan.rollouts);
    if (!candidates.length) throw Error('no reliable preference variant');
    return {...candidates[0].plan,id:553,count:64,seed:553,strategyCount:128,
        opponents:['strategy','random','tactical','teacher','parent','screen','current'],
        sources:candidates.map(r=>r.id),expectedPreference:candidates[0].preference};
}

async function run(name) {
    const plan=name==='interventionConfirm'?await trial.select():name==='preferenceConfirm'?await preferenceFinalist():name==='strategyConfirm'?await selectStrategy():name==='beliefConfirm'?await confirmation():plans[name];
    const evaluator=plan?.strategy?await verified(require('./strategy_value').output):null;
    if (evaluator && !evaluator.passed) throw Error('held out value error did not improve');
    if (!plan) throw Error('unknown live trial');
    let preference;
    if (plan.learned) {
        const {target}=require('./preference_trial');
        const report=await verified(target+'/report.json');
        const selected=await verified(target+'/selection.json');
        if (!report.passed || selected.id!==report.id || selected.model.kind!==report.kind ||
            selected.model.kind==='transformer') throw Error('incompatible preference model');
        preference=selected.model;
        if (plan.expectedPreference && plan.expectedPreference!==digest(preference)) throw Error('changed scorer');
    }
    const calibration=plan.integration?await verified(trial.output):null;
    if (calibration && calibration.model!==digest(preference)) throw Error('incompatible calibration');
    if (plan.approximate) {
        const report=await verified(audit.dir+'/report.json');
        if (!report.result.passed || digest(report.hashes)!==digest(await audit.signature()))
            throw Error('missing current reconstruction audit');
    } else if (plan.rollouts && name!=='smoke') {
        const smoke=await verified(directory(plans.smoke.id)+'/report.json');
        if (!smoke.reliable) throw Error('live reconstruction coverage below threshold');
    }
    const dir=plan.integration?trial.directory(plan.id):directory(plan.id),startTime=Date.now();
    await fs.mkdir(dir,{recursive:true});
    const lock=await acquireRunLock(dir);
    try {
        const parents=await models(),data=await settings(),pool=await prior();
        const {model}=await verified('models/diagnostics/run_0511_corrections/model2.json');
        const hashes=await Promise.all([__filename,live.executable,...['./live_search','./live_worlds','./expanded_actions',
            './rollout_pair','./correction_model','./correction_features','../tools/planner_beliefs','../tools/opening_world',
            '../tools/position_simulator','../external/pokemon-showdown/dist/sim/battle'].map(f=>require.resolve(f))].map(hashFile));
        if (plan.approximate) hashes.push(...await audit.signature());
        if (calibration) hashes.push(digest(calibration),await hashFile(require.resolve('./intervention_trial')));
        if (preference) hashes.push(digest(preference));
        if (evaluator) hashes.push(digest(evaluator));
        const id=digest([plan,limits,parents,data.id,pool.hash,hashes,model]);
        const opponents=plan.opponents??['random','tactical','parent','teacher'];
        const jobs=opponents.flatMap(opponent=>parents.map((_,i)=>({opponent,i})));
        const gate=await resources({...require('./trial.json'),gpus:[]});
        const singleLane=plan.integration || plan.rollouts && !plan.strategy && name!=='beliefConfirm';
        const results=await parallel(jobs,singleLane?1:2,gate,startTime+7200000,async(job,lane)=>{
            const {opponent,i}=job;
            const count=opponent==='previous'?plan.previousCount??plan.count:opponent==='strategy'?plan.strategyCount??plan.count:opponent==='current'?plan.currentCount??plan.count:plan.count;
            const direct=['parent','teacher','screen','current','strategy','previous'].includes(opponent);
            const path=dir+'/'+opponent+'_'+i+'.json';
            const state=await resume(path,digest([id,job]),{games:[]});
            if (state.games.length===count) return state.games;
            const check=plan.integration?()=>trial.battleCapacity(gate.gate,startTime+7200000):lane.check;
            const config={...limits,...plan,calibration:calibration?.bins,preference,net:evaluator?.net,check};
            const control={...limits,rollouts:4,approximate:true,check};
            if (opponent==='previous') Object.assign(control,{net:evaluator.net,responses:true,preference});
            if (opponent==='strategy') Object.assign(control,{net:evaluator.net,responses:true});
            for (;;) {
                await lane.check();
                const agent=await live.start(parents[i],data,pool,model,config);
                let other;
                try {
                    if (opponent==='previous'||opponent==='current'||opponent==='strategy') other=await live.start(parents[i],data,pool,model,control);
                    else if (opponent==='screen') other=await live.start(parents[i],data,pool,model,{...limits,rollouts:0});
                    else if (direct) other=await start(parents[i],opponent==='teacher'?'defense':'raw',data);
                    for (let n=state.games.length;n<count;n++) {
                        if (plan.integration) await check();
                        else await lane.check();
                        const seed=(plan.seed??(plan.rollouts && name!=='smoke'?525:plan.id))*1000000+i*100000+(direct?50000:0);
                        const index=direct?Math.floor(n/2):n,reverse=direct?n%2:0;
                        // independent search randomness without access to team generation seeds
                        config.seed=inferenceSeed(plan.strategy?84051+plan.seed:84051,i*(plan.strategy?1000:100)+n,2);
                        control.seed=config.seed;
                        const views=[];
                        if (plan.integration) config.inspect=(view,r)=>{views[r.index]=view;};
                        const before=performance.now();
                        const game=await (reverse?other:agent).game(0,null,'native',seed,index,
                            direct?'historical':opponent,reverse?agent:other);
                        state.games.push({lane:i,index,reverse,score:(1+game.result.reward*(reverse?-1:1))/2,
                            problem:plan.integration?trial.problem(views,agent.records,n):null,
                            confirmed:game.choice_rejections.length,records:agent.records,seconds:(performance.now()-before)/1000});
                        if (plan.rollouts || (n+1)%4===0) await publish(path,state);
                    }
                    console.log(name,opponent,i,state.games.length,'games',Math.round((Date.now()-startTime)/1000)+'s');
                    return state.games;
                } catch (error) {
                    if (!plan.integration || !error.message.includes(trial.interruption)) throw error;
                    state.interruptions=(state.interruptions??0)+1;
                    await publish(path,state);
                    console.log(name,'paused before saving game',state.games.length+1);
                } finally {await Promise.all([agent.close(),other?.close()]);}
            }
        });
        const stats=profile(results.flat());
        const scores={};
        if (name!=='smoke') for (const opponent of opponents) {
            const rows=results.filter((_,i)=>jobs[i].opponent===opponent).flat();
            if (['parent','teacher','screen','current','strategy','previous'].includes(opponent)) scores[opponent]={...headToHead(rows),paired:pairedEvidence(rows)};
            else {
                const pairs=[];
                for (let i=0;i<rows.length;i+=2) pairs.push((rows[i].score+rows[i+1].score)/2);
                const score=pairs.reduce((a,b)=>a+b)/pairs.length;
                const margin=2*Math.sqrt(pairs.reduce((s,v)=>s+(v-score)**2,0)/(pairs.length*(pairs.length-1)));
                scores[opponent]={games:rows.length,score,wins:rows.filter(r=>r.score===1).length,
                    draws:rows.filter(r=>r.score===0.5).length,approximate95:[Math.max(0,score-margin),Math.min(1,score+margin)]};
            }
        }
        const report={id,plan,limits,stats,calibration:calibration?digest(calibration):null,
            attribution:plan.integration?trial.attribution(results.flat()):null,preference:preference?digest(preference):null,evaluator:evaluator?digest(evaluator):null,
            auditDirectory:plan.approximate?audit.dir:null,audit:plan.approximate?digest(await audit.signature()):null,reliable:!!plan.rollouts&&reliable(stats),scores};
        await publish(dir+'/report.json',report);
        console.log(stats,scores,report.attribution?.all);
    } finally {await lock.release();}
}
if (require.main===module) run(process.argv[2]).catch(e=>{console.error(e.stack.slice(0,750));process.exitCode=1;});
module.exports={profile,reliable,finalist,pairedEvidence};

