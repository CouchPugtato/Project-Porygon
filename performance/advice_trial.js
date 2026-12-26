'use strict';

const fs=require('node:fs/promises');
const {verified}=require('./native');
const {inputs,play,summarize,promote,plan}=require('./curve_live');
const {calibrate,policy,trace,modes}=require('./advice_policy');
const {load,registry,mean}=require('./matched_pairs');
const {freeze}=require('./matched_scale');
const {resources,parallel}=require('./scheduler');
const {acquireRunLock,inferenceSeed}=require('../tools/counterfactual_rollout');
const {digest}=require('../tools/entity_trial');
const {hashFile}=require('../tools/tactical_teacher_smoke');

const dir='models/diagnostics/run_0572_advice';
const design={modes,sizes:plan.sizes,screen:60,confirm:200,field:60,minimum:0.55,alpha:0.05,
    gate:'reliable screen above half and above same size control with positive matched replay gain before confirmation',
    coverage:0.95,opponents:plan.opponents,seed:572000000};
const folder=(stage,mode,size)=>dir+'/'+stage+'_'+mode+'_'+size;

function sample(views,records,n) {
    const rows=records.map(trace);
    const decisions=rows.flatMap((r,i)=>r?[{...r,index:i}]:[]);
    const options=decisions.filter(r=>r.gap>0 && r.reason!=='weak evidence' && r.reason!=='deadline' &&
        r.proposed!==(r.accepted?r.tactical:r.played));
    const preferred=options.filter(r=>r.accepted===(n%3===0));
    const pool=preferred.length?preferred:options;
    const pick=pool.length?pool[inferenceSeed(57142,n,3)%pool.length]:null;
    const problem=pick?{view:views[pick.index],index:pick.index,
        commands:[pick.accepted?pick.tactical:pick.played,pick.proposed]}:null;
    return {decisions,problem};
}

function breakdown(games) {
    const rows=games.flatMap(g=>g.decisions);
    const groups={};
    for (const row of rows) {
        for (const key of ['all',row.phase,row.kind,row.reason]) (groups[key]??=[]).push(row);
    }
    for (const [key,list] of Object.entries(groups)) {
        const probabilities=list.map(r=>r.confidence).sort((a,b)=>a-b);
        const q=f=>probabilities[Math.floor((list.length-1)*f)];
        groups[key]={n:list.length,accepted:list.filter(r=>r.accepted).length,
            meanGap:mean(list.map(r=>r.gap)),confidence:[q(0.1),q(0.5),q(0.9)]};
    }
    return groups;
}

function ranking(reports) {
    if (reports.length!==modes.length*plan.sizes.length) throw Error('incomplete comparison');
    const candidates=[];
    for (const size of plan.sizes) {
        const subset=reports.filter(r=>r.size===size);
        const base=subset.find(r=>r.mode==='current');
        if (!base?.reliable || modes.some(mode=>!subset.some(r=>r.mode===mode)) ||
            subset.some(r=>r.stage!=='screen'||r.score.games!==design.screen*3))
            throw Error('missing matched control');
        for (const r of subset) if (r.reliable && r.score.score>Math.max(0.5,base.score.score))
            candidates.push(r);
    }
    return candidates.sort((a,b)=>b.score.score-a.score.score||a.stats.meanMs-b.stats.meanMs);
}

async function setup() {
    const ctx=await inputs(true);
    const seen=registry();
    const validation=await load('validation',seen);
    const source=await verified('models/diagnostics/run_0569_learning_curve/protocol.json');
    if (digest(seen.hashes)!==digest(source.source.slice(3,6))) throw Error('validation data changed');
    const scales=Object.fromEntries(ctx.selection.candidates.map(c=>[c.size,c.models.map(m=>calibrate(m,validation))]));
    const files=await Promise.all([__filename,require.resolve('./advice_policy'),require.resolve('./advice_replay'),
        require.resolve('./curve_live'),require.resolve('./matched_pairs')].map(hashFile));
    const manifest={design,scales,files,source:ctx.manifest};
    return {...ctx,manifest,scales,id:digest(manifest)};
}

async function read(ctx,stage,mode,size) {
    const r=await verified(folder(stage,mode,size)+'/report.json');
    if (r.id!==digest([ctx.id,stage,mode,size])||r.mode!==mode||r.stage!==stage||r.size!==size)
        throw Error('trial mismatch');
    return r;
}

async function finalist(ctx) {
    const reports=[];
    for (const size of plan.sizes) for (const mode of modes) reports.push(await read(ctx,'screen',mode,size));
    const best=ranking(reports)[0];
    if (!best) throw Error('no reliable screen improvement');
    return best;
}

async function run(ctx,stage,mode,size) {
    const path=folder(stage,mode,size);
    await fs.mkdir(path,{recursive:true});
    const lock=await acquireRunLock(path);
    const id=digest([ctx.id,stage,mode,size]);
    const count=stage==='screen'?design.screen:stage==='confirm'?design.confirm:design.field;
    const local={...ctx,id,count,draw(draw){
        draw.seed+=design.seed-570000000;
        draw.search=inferenceSeed(draw.search,572,3);
    },capture(player,draw,i,n){
        const views=[];
        player.advice=policy(mode,ctx.scales[size][draw.model]);
        player.inspect=(view,r)=>{views[r.index]=view;};
        return records=>sample(views,records,n+i*count);
    }};
    try {
        const gate=await resources(require('./trial.json')),deadline=Date.now()+7000000;
        const states=await parallel([0,1,2],2,gate,deadline,(i,lane)=>play(local,stage,size,lane,i,gate,deadline,path+'/'+i+'.json'));
        const r=summarize(stage,size,id,states);
        r.mode=mode;
        r.decisions=breakdown(states.flatMap(s=>s.games));
        r.extraSearches=states.flatMap(s=>s.games).flatMap(g=>g.records).filter(r=>r.rollouts>4).length;
        await freeze(path+'/report.json',r);
        console.log(stage,mode,size,r.score.wins,r.score.games,r.reliable,r.stats.coverage,r.extraSearches);
    } finally {await lock.release();}
}

async function main(stage,mode,size) {
    const ctx=await setup();
    await fs.mkdir(dir,{recursive:true});
    if (stage==='register') return freeze(dir+'/plan.json',ctx.manifest);
    if (digest(await verified(dir+'/plan.json'))!==ctx.id) throw Error('changed protocol');
    if (stage==='screen') {
        if (!modes.includes(mode)||!plan.sizes.includes(size)) throw Error('unknown screen');
        return run(ctx,stage,mode,size);
    }
    const best=await finalist(ctx);
    if (stage==='select') return console.log(best.mode,best.size,best.score);
    const replay=await verified(dir+'/winner_replay/report.json');
    if (replay.source!==best.id || !replay.passed) throw Error('replay gate failed');
    if (stage!=='confirm') {
        const confirm=await read(ctx,'confirm',best.mode,best.size);
        if (!promote(confirm)||confirm.stats.coverage<design.coverage||!plan.opponents.includes(stage))
            throw Error('confirmation gate failed');
    }
    await run(ctx,stage,best.mode,best.size);
}
if (require.main===module) main(process.argv[2],process.argv[3],Number(process.argv[4])).catch(e=>{
    console.error(e.stack.slice(0,1200));process.exitCode=1;
});
module.exports={setup,read,dir,folder,finalist,ranking,sample,breakdown};

