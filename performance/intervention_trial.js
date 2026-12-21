'use strict';

const fs=require('node:fs/promises');
const {profiles,calibrate}=require('./interventions');
const {verified}=require('./native');
const {digest,publish}=require('../tools/entity_trial');
const {acquireRunLock}=require('../tools/counterfactual_rollout');
const {parallel,resources}=require('./scheduler');
const {hashFile}=require('../tools/tactical_teacher_smoke');
const {file}=require('./preference_data');
const {root,split,seedFor}=require('./strategy_data');
const {encode,target}=require('./preference_trial');
const {compare}=require('./preference_model');

const rootDir='models/diagnostics/run_0554_interventions';
const output=rootDir+'/calibration.json';
const stages=Object.keys(profiles);
const directory=id=>'models/diagnostics/run_0'+id+'_live_search_guarded';
const plans=Object.fromEntries(stages.map((integration,i)=>[integration,{
    id:556+i,count:44,seed:556,rollouts:4,approximate:true,strategy:'responses',
    responses:true,learned:true,integration,opponents:['previous']
}]));

const interruption='intervention capacity pause';

async function battleCapacity(gate,deadline) {
    // stop at the first blocked sample before waiting on the battle clock
    let sampled=false;
    const ready=await gate.waitForCapacity(()=>{
        if (sampled || Date.now()>=deadline) return false;
        sampled=true;
        return true;
    });
    if (Date.now()>=deadline) throw Error('experiment deadline reached');
    if (ready===false) throw Error(interruption);
}

async function fit(check) {
    const {model}=await verified(target+'/selection.json');
    const manifest=await verified(root+'/manifest.json');
    const rows=[],sources=[];
    for (let block=20;block<24;block++) for (let lane=0;lane<3;lane++) {
        await check();
        const state=await verified(file(block*3+lane));
        const path=root+'/'+state.seed+'.json';
        const meta=manifest.sources.find(s=>s.seed===state.seed);
        if (split(block)!=='selection'||state.split!=='selection'||state.seed!==seedFor(lane,block)||
            meta?.split!=='selection'||await hashFile(path)!==meta.hash) throw Error('invalid calibration split');
        sources.push(digest(state));
        const games=new Map((await verified(path)).games.map(g=>[g.index,g]));
        for (const row of state.rows) {
            const example=encode(games.get(row.index),row);
            rows.push({...compare(model,example),first:example.label.first});
        }
    }
    const bins=calibrate(rows);
    const result={sources,model:digest(model),bins,examples:rows.length};
    await publish(output,result);
    console.log(result.examples,bins);
}

function problem(views,records,index) {
    // one position per game with reserved space for rejected advice
    const choices=records.filter(r=>r.simulated && r.previous!==r.proposed && r.proposed);
    const priority=r=>Number(r.detail.accepted===(index%3!==0))*4+
        Number(r.preference.source!=='shortlist')+Number(r.preference.override)*2;
    const row=choices.sort((a,b)=>priority(b)-priority(a)||b.preference.gap-a.preference.gap)[0];
    if (!row) return null;
    const commands=[...new Set([row.previous,row.proposed,row.tactical,row.detail.played,...row.simulated])];
    return {view:views[row.index],turnIndex:row.index,commands};
}

function attribution(games) {
    const groups={};
    for (const game of games) for (const row of game.records) {
        const d=row.detail;
        const tags=['all',d.phase,d.category,d.us+'v'+d.them,d.agreement===null?'unrated':d.agreement?'agree':'disagree',
            d.forced?'forced':'ordinary'];
        if (row.preference) tags.push('proposal '+row.preference.kind,'origin '+row.preference.source);
        for (const tag of tags) {
            const g=groups[tag]??={n:0,scored:0,recommended:0,accepted:0,extra:0,changed:0};
            g.n++;
            g.scored+=Number(!!row.proposed);
            g.recommended+=Number(d.recommended);
            g.accepted+=Number(d.accepted);
            g.extra+=Number(!!row.intervention);
            g.changed+=Number(!!row.previous && row.previous!==d.played);
        }
    }
    return groups;
}

function qualifies(report) {
    const g=report.attribution.all;
    return report.reliable && !report.stats.reasons['invalid branch'] && report.stats.p95Ms<1500 &&
        report.scores.previous.score>=0.47 && g.extra>=20 && g.accepted/g.n>347/19768;
}

async function select() {
    const reports=[];
    for (const name of stages) {
        const plan=plans[name];
        const r=await verified(directory(plan.id)+'/report.json');
        if (digest(r.plan)!==digest(plan)||r.scores.previous.games!==3*plan.count||
            reports.some(a=>a.audit!==r.audit||a.preference!==r.preference||a.calibration!==r.calibration))
            throw Error('incompatible intervention trials');
        reports.push(r);
    }
    const ranked=reports.filter(qualifies).sort((a,b)=>b.scores.previous.score-a.scores.previous.score ||
        b.attribution.all.extra-a.attribution.all.extra);
    if (!ranked.length) throw Error('no reliable profile cleared the coverage and strength screen');
    return {...ranked[0].plan,id:563,count:64,previousCount:128,seed:563,
        opponents:['previous','random'],sources:reports.map(r=>r.id)};
}

async function run() {
    await fs.mkdir(rootDir,{recursive:true});
    const lock=await acquireRunLock(rootDir);
    try {
        await parallel([0],1,await resources(require('./trial.json')),Date.now()+7200000,(_,lane)=>fit(lane.check));
    } finally {await lock.release();}
}
if (require.main===module) run().catch(e=>{console.error(e.stack);process.exitCode=1;});
module.exports={battleCapacity,interruption,plans,output,problem,attribution,qualifies,select,directory};
