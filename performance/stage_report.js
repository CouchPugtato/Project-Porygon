'use strict';

const {dir,file,plan,phases,gap,stop}=require('./stage_pilot');
const {agreement,estimate,wilson}=require('./rollout_report');
const {verified}=require('./native');
const {digest,publish}=require('../tools/entity_trial');

function counts(objects) {
    const total={};
    for (const object of objects)
        for (const [key,n] of Object.entries(object)) total[key]=(total[key]??0)+n;
    return total;
}

function inspect(state) {
    const {sample,phase,index}=state;
    const {panels,key,commands,attempts,rejected}=sample;
    if (!state.complete || phases[index]!==phase || panels.length!==2 || commands.length!==2 ||
        commands[0]===commands[1]) throw Error('invalid sample '+index);
    for (const [i,panel] of panels.entries()) {
        if (!stop(panel,i) || panel.some((r,j)=>r.branches!==(j?2:3) ||
            r.scores.length!==2 || r.scores.some(s=>![0,0.5,1].includes(s)) || !r.roster ||
            stop(panel.slice(0,j),i))) throw Error('invalid sampling budget '+index);
    }
    const draws=panels.flat();
    if (attempts[0]+attempts[1]!==draws.length+Object.values(rejected).reduce((a,b)=>a+b,0) ||
        new Set(draws.map(r=>r.seed)).size!==draws.length) throw Error('sampling mismatch '+index);
    const rosters=new Set(panels[0].map(r=>r.roster));
    const fresh=panels[1].filter(r=>!rosters.has(r.roster));
    return {key,index,phase,turn:sample.turn,side:sample.side,flags:sample.flags,
        panels:panels.map(p=>estimate(p.map(gap)).value),
        distinct:new Set(draws.map(r=>r.roster)).size,fresh:fresh.length,
        freshGap:estimate(fresh.map(gap))?.value??null,
        early:estimate(panels[0].slice(0,8).map(gap)).value,
        budget:panels[0].length,unchanged:panels[1].filter(r=>gap(r)===0).length};
}

function evaluate(rows) {
    const metrics=agreement(rows);
    // separate criteria for the larger pilot
    delete metrics.passed;
    const {signs,heldOutGain,versusTeacher}=metrics;
    const checks={
        decisive:(signs?.n??0)>=plan.minimumDecisive,
        rate:(signs?.rate??0)>=plan.minimumRate,
        lower:(signs?.interval[0]??0)>plan.lower,
        parent:heldOutGain.value>=plan.parentGain,
        teacher:versusTeacher.value>plan.teacherGain
    };
    const novel=rows.filter(r=>r.freshGap!==null);
    const early=agreement(rows.map(r=>({panels:[r.early,r.panels[1]]})));
    const changes=rows.filter(r=>(r.early>0)!==(r.panels[0]>0));
    const extraGain=estimate(rows.map(r=>(Number(r.panels[0]>0)-Number(r.early>0))*r.panels[1]));
    const opportunities=rows.filter(r=>r.panels[1]!==0);
    const correct=opportunities.filter(r=>(r.panels[0]>0)===(r.panels[1]>0));
    const wins=rows.filter(r=>r.panels[0]>0);
    return {n:rows.length,...metrics,checks,
        corrections:wins.length,
        includingSearchTies:wilson(correct.length,opportunities.length),
        firstEight:{signs:early.signs,gain:early.heldOutGain,changes:changes.length,extraGain},
        eligible:Object.values(checks).every(Boolean),
        teacherOverParent:estimate(rows.map(r=>r.panels[1])),
        equalOutcomes:rows.reduce((s,r)=>s+r.unchanged,0)/(rows.length*plan.holdout),
        budget:counts(rows.map(r=>({[r.budget]:1}))),
        oneRoster:rows.filter(r=>r.distinct===1).length,
        meanRosters:estimate(rows.map(r=>r.distinct)).value,
        unseenRosterDraws:rows.reduce((s,r)=>s+r.fresh,0),
        unseenRosterSigns:agreement(novel.map(r=>({panels:[r.panels[0],r.freshGap]}))).signs};
}

function summarize(states) {
    const rows=states.map(inspect);
    if (rows.length!==phases.length || rows.some((r,i)=>r.index!==i) ||
        new Set(rows.map(r=>r.key)).size!==rows.length || new Set(states.map(s=>s.sample.seed)).size!==rows.length)
        throw Error('missing or duplicated position');
    const samples=states.map(s=>s.sample);
    const overall=evaluate(rows);
    const byStage={};
    for (const phase of Object.keys(plan.counts))
        byStage[phase]=evaluate(rows.filter(r=>r.phase===phase));
    return {trainingEligible:overall.eligible,overall,byStage,
        flags:counts(rows.flatMap(r=>r.flags.map(flag=>({[flag]:1})))),
        skipped:counts(states.map(s=>s.skips)),rejected:counts(samples.map(s=>s.rejected)),
        retries:counts(samples.map(s=>s.retries)),replayChecks:2*rows.length,
        branches:samples.flatMap(s=>s.panels.flat()).reduce((n,r)=>n+r.branches,0),rows};
}

async function load() {
    const manifest=await verified(dir+'/plan.json');
    const done=await verified(dir+'/complete.json');
    if (manifest.id!==done.id || digest(plan)!==digest(manifest.plan)) throw Error('plan changed');
    const states=[];
    for (let i=0;i<phases.length;i++) {
        const state=await verified(file(i));
        if (state.id!==digest([done.id,i])) throw Error('position identity mismatch');
        states.push(state);
    }
    if (done.checksum!==digest(states)) throw Error('changed rollout data');
    return {id:done.id,states};
}

async function report() {
    const {id,states}=await load();
    const {rows,...summary}=summarize(states);
    await publish(dir+'/report.json',{id,summary,rows});
    console.log(JSON.stringify(summary,null,2));
}
if (require.main===module) report().catch(e=>{console.error(e);process.exitCode=1;});
module.exports={inspect,evaluate,summarize,load};

