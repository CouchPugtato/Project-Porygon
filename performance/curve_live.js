'use strict';

const fs=require('node:fs/promises');
const {verified}=require('./native');
const {models}=require('./search_data');
const {headToHead}=require('./native_audit');
const {settings,start}=require('./forecast_player');
const live=require('./live_search');
const {prior}=require('./rollout_world');
const {resources,parallel}=require('./scheduler');
const {profile,pairedEvidence,reliable}=require('./live_trial');
const {battleCapacity,interruption,output}=require('./intervention_trial');
const {signature,validate}=require('./belief_audit');
const {resume}=require('../tools/entity_scale');
const {digest,publish}=require('../tools/entity_trial');
const {acquireRunLock,inferenceSeed}=require('../tools/counterfactual_rollout');
const {hashFile}=require('../tools/tactical_teacher_smoke');
const {freeze}=require('./matched_scale');

const source='models/diagnostics/run_0569_learning_curve';
const dir='models/diagnostics/run_0570_curve_live';
const plan={sizes:[250,500,1000],screen:80,confirm:200,field:60,
    seats:3,seeds:5,primary:'agreement',minimum:0.55,alpha:0.05,
    opponents:['random','tactical','teacher','parent'],seconds:7000};

function assignment(stage,lane,n) {
    const direct=!['random','tactical'].includes(stage);
    const batch=stage==='screen'?0:stage==='confirm'?1:2+plan.opponents.indexOf(stage);
    const index=direct?Math.floor(n/2):n;
    return {index,reverse:direct?n%2:0,model:Math.floor(index/2)%plan.seeds,
        seed:570000000+batch*1000000+lane*100000,
        search:inferenceSeed(85700+batch,lane*1000+n,2)};
}

function select(reports) {
    if (reports.length!==plan.sizes.length || reports.some((r,i)=>r.size!==plan.sizes[i] ||
        r.score.games!==plan.screen*plan.seats || r.stage!=='screen'||r.id!==reports[0].id))
        throw Error('inconsistent screen');
    const ready=reports.filter(r=>r.reliable && r.score.score>0.5);
    return ready.sort((a,b)=>b.score.score-a.score.score||a.size-b.size)[0]?.size??null;
}

function promote(r) {
    return r.stage==='confirm' && r.reliable && r.score.games===plan.confirm*plan.seats &&
        r.score.score>=plan.minimum && r.score.paired.twoSided<plan.alpha;
}

async function inputs(integration=false) {
    const protocol=await verified(source+'/protocol.json');
    const report=await verified(source+'/1000/report.json');
    const selection=await verified(source+'/1000/selection.json');
    const hashes=await signature();
    const reviewed={
        2:'f60b4eec30290b6a370a242d877d983b2739cd079a43966c6c2b0f737383bfa6',
        3:'bd1beb33cb5e75425081f0c78f24930a97ab20102561a416d9ec8a88a7af0601',
        13:'0fdd9ae0bf9c2235d4eae3b31ffebdf59b6d6d153c99a596943530e7d4926d15',
        15:'d27e7de5891ed0bb696ea7fc2bbadda1c994a3de042b7a273cc96cd1d23146e2',
    };
    if (digest(selection)!==report.selection || report.id!==digest(protocol) ||
        selection.id!==report.id || hashes.length!==protocol.audit.length ||
        hashes.some((h,i)=>h!==protocol.audit[i] && !(integration && ([4,5].includes(i)||reviewed[i]===h)))) throw Error('frozen scorers changed');
    const incumbent=await verified('models/diagnostics/run_0563_live_search_guarded/report.json');
    const calibration=await verified(output);
    const {model:preference}=await verified(require('./preference_trial').target+'/selection.json');
    const evaluator=await verified(require('./strategy_value').output);
    if (incumbent.plan.integration!=='agreement'||incumbent.plan.rollouts!==4 ||
        incumbent.preference!==digest(preference)||incumbent.evaluator!==digest(evaluator)||
        incumbent.calibration!==digest(calibration)) throw Error('incumbent mismatch');
    const parents=await models(),data=await settings(),pool=await prior();
    const {model}=await verified('models/diagnostics/run_0511_corrections/model2.json');
    const files=await Promise.all([__filename,...['./live_trial','./native_audit','./intervention_trial','./resident',
        './forecast_player','../tools/counterfactual_rollout'].map(k=>require.resolve(k))].map(hashFile));
    const manifest={plan,files,hashes,parents,data:data.id,pool:pool.hash,model:digest(model),
        reference:incumbent.id,selection:report.selection,trainingSeeds:protocol.protocol.seeds};
    const config={...incumbent.limits,rollouts:4,integration:'agreement',responses:true,approximate:true,
        calibration:calibration.bins,net:evaluator.net,preference};
    return {manifest,id:digest(manifest),config,selection,parents,data,pool,model};
}

async function play(ctx,stage,size,lane,i,gate,deadline,path) {
    const {id,config,parents,data,pool,model,selection}=ctx;
    const count=ctx.count??(stage==='screen'||stage==='confirm'?plan[stage]:plan.field);
    const candidate=selection.candidates.find(c=>c.size===size);
    if (candidate?.models.length!==plan.seeds || candidate.models.some(m=>m.members.length!==5))
        throw Error('expected five independent scorers');
    const state=await resume(path,digest([id,stage,size,i]),{games:[],pauses:0});
    const parent=parents[i],check=()=>battleCapacity(gate.gate,deadline);
    const control={...config,check},player={...config,check};
    while (state.games.length<count) {
        await lane.check();
        const agent=await live.start(parent,data,pool,model,player);
        let other;
        try {
            if (stage==='screen'||stage==='confirm') other=await live.start(parent,data,pool,model,control);
            if (stage==='teacher'||stage==='parent') other=await start(parent,stage==='teacher'?'defense':'raw',data);
            for (let n=state.games.length;n<count;n++) {
                await check();
                const draw=assignment(stage,i,n);
                if (ctx.draw) ctx.draw(draw,stage,i,n);
                player.seed=control.seed=draw.search;
                player.preference=candidate.models[draw.model];
                let validated=0;
                // check full player projections on both sides of the opening block
                const inspect=(view,worlds,cmd)=>{
                    for (const world of worlds) {
                        validate(view,world,cmd);
                        validated++;
                    }
                };
                player.audit=control.audit=stage==='screen'&&n<4?inspect:undefined;
                const capture=ctx.capture?.(player,draw,i,n);
                const before=performance.now();
                const game=await (draw.reverse?other:agent).game(0,null,'native',draw.seed,draw.index,
                    other?'historical':stage,draw.reverse?agent:other);
                const seconds=(performance.now()-before)/1000;
                const score=(1+game.result.reward*(draw.reverse?-1:1))/2;
                const brief=rows=>rows.map(({ms,turn,reason,eligible,worlds,native,rollouts,preferenceChanged,
                    intervention,reference,update,preference,changed,choice})=>({ms,turn,reason,eligible,worlds,native,
                    rollouts,preferenceChanged,intervention,reference,update:{effective:update?.effective},
                    preference:{override:preference?.override},changed,choice}));
                state.games.push({...capture?.(agent.records),...draw,lane:i,seconds,score,validated,confirmed:game.choice_rejections.length,
                    records:brief(agent.records),control:other?.records?brief(other.records):[]});
                await publish(path,state);
                if ((n+1)%40===0) console.log(stage,size,i,n+1,'of',count);
            }
        } catch (error) {
            if (!error.message.includes(interruption)) throw error;
            state.pauses++;
            await publish(path,state);
        } finally {await Promise.all([agent.close(),other?.close()]);}
    }
    return state;
}

function summarize(stage,size,id,states) {
    const games=states.flatMap(s=>s.games);
    const stats=profile(games);
    const control=games.some(g=>g.control.length)?profile(games.map(g=>({...g,records:g.control}))):null;
    const valid=s=>reliable(s)&&!s.reasons['invalid branch']&&!s.reasons.deadline&&s.p95Ms<1500;
    const validated=games.reduce((n,g)=>n+g.validated,0);
    const quality=valid(stats)&&(!control||valid(control))&&(stage!=='screen'||validated>=100);
    const rate=rows=>rows.reduce((n,g)=>n+g.score,0)/rows.length;
    const bySeed=Array.from({length:plan.seeds},(_,i)=>rate(games.filter(g=>g.model===i)));
    const score=['random','tactical'].includes(stage)?{score:rate(games),games:games.length,
        wins:games.filter(g=>g.score===1).length,draws:games.filter(g=>g.score===0.5).length}:
        {...headToHead(games),paired:pairedEvidence(games)};
    return {stage,size,id,stats,control,validated,score,bySeed,reliable:quality,pauses:states.reduce((n,s)=>n+s.pauses,0)};
}

async function main(stage,size) {
    const ctx=await inputs();
    await fs.mkdir(dir,{recursive:true});
    if (stage==='register') {
        await freeze(dir+'/plan.json',ctx.manifest);
        console.log(ctx.id);
        return;
    }
    if (digest(await verified(dir+'/plan.json'))!==ctx.id) throw Error('live protocol changed');
    if (stage!=='screen') {
        const reports=await Promise.all(plan.sizes.map(n=>verified(dir+'/screen_'+n+'/report.json')));
        if (reports.some(r=>r.id!==ctx.id)) throw Error('stale comparison');
        size=select(reports);
        if (!size) throw Error('no reliable candidate ahead of incumbent');
        if (stage!=='confirm') {
            const r=await verified(dir+'/confirm_'+size+'/report.json');
            if (r.id!==ctx.id || r.size!==size || !promote(r) || !plan.opponents.includes(stage))
                throw Error('head to head gate not cleared');
        }
    }
    if (!plan.sizes.includes(size)) throw Error('invalid candidate');
    const path=dir+'/'+stage+'_'+size;
    await fs.mkdir(path,{recursive:true});
    const lock=await acquireRunLock(path);
    try {
        const gate=await resources(require('./trial.json')),deadline=Date.now()+plan.seconds*1000;
        const states=await parallel([0,1,2],2,gate,deadline,(i,lane)=>play(ctx,stage,size,lane,i,gate,deadline,path+'/'+i+'.json'));
        const r=summarize(stage,size,ctx.id,states);
        await freeze(path+'/report.json',r);
        console.log(r.score,r.bySeed,r.reliable,r.validated,r.stats.reasons,r.control?.reasons);
    } finally {await lock.release();}
}
if (require.main===module) main(process.argv[2],Number(process.argv[3])).catch(e=>{console.error(e.stack.slice(0,950));process.exitCode=1;});
module.exports={inputs,play,summarize,assignment,select,promote,plan};

