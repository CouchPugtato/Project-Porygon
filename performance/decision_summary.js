'use strict';

const {root}=require('./decision_audit');
const {verified}=require('./native');
const {freeze}=require('./matched_scale');
const {digest}=require('../tools/entity_trial');
const {estimate}=require('./rollout_report');
const {schedule}=require('./decision_suite');
const {assess}=require('./review_match');
const dir='models/diagnostics/run_0574_review';

async function load(plan,attempt,stage) {
    const path=dir+'/'+attempt+'_'+stage+'_champion';
    const report=await verified(path+'/report.json');
    if (report.protocol!==digest(plan)||report.attempt!==attempt||report.stage!==stage||report.opponent!=='champion')
        throw Error('incompatible benchmark');
    const games=[];
    const draws=schedule(stage,'champion',attempt);
    for (let k=0;k<Math.ceil(draws.length/24);k++) {
        for (let i=0;i<3;i++) {
            const block=await verified(path+'/'+k+'_'+i+'.json');
            if (block.id!==digest([report.id,k,i])) throw Error('wrong shard');
            games.push(...block.games);
        }
    }
    games.sort((a,b)=>a.index-b.index||a.reverse-b.reverse||a.lane-b.lane);
    const checked=assess(games,stage,'champion',attempt);
    for (const key of Object.keys(checked)) if (digest(checked[key])!==digest(report[key])) throw Error('inconsistent '+key);
    const {score,stats,control,changed,valid,advance,reasons}=report;
    return {attempt,stage,score,changed,valid,advance,reasons,settings:plan.variants[attempt],
        decisions:stats.decisions,meanMs:stats.meanMs,p95Ms:stats.p95Ms,incumbentMeanMs:control.meanMs,
        byLane:[0,1,2].map(i=>estimate(games.filter(g=>g.lane===i).map(g=>g.score)).value),
        sideScores:[0,1].map(i=>estimate(games.filter(g=>(g.index%2^Number(g.reverse))===i).map(g=>g.score)).value)};
}

async function main() {
    const plan=await verified(dir+'/plan.json');
    const incumbent=await verified('models/diagnostics/run_0563_live_search_guarded/report.json');
    const audit=await verified(root+'/analysis_1000.json');
    const reference=await verified(root+'/confirmation/agreement.json');
    const responses=await verified(root+'/responses_250.json');
    const gate=await verified(root+'/gate_1000.json');
    if (plan.champion!==incumbent.id||plan.reference!==digest(reference)||!reference.qualified||
        reference.source[0]!==audit.id||gate.id!==audit.id) throw Error('different champion or audit');
    const trials=[];
    for (const i of plan.variants.keys()) {
        const screen=await load(plan,i,'screen');
        trials.push(screen);
        if (screen.advance) trials.push(await load(plan,i,'confirm'));
    }
    const ranking=Object.entries(reference.sources).map(([source,data])=>({source,
        recommendations:data.recommended,meanGain:data.gain,contribution:data.contribution}))
        .sort((a,b)=>b.contribution.value-a.contribution.value);
    const eligible=trials.filter(t=>t.stage==='confirm'&&t.advance).map(t=>t.attempt);
    const report={incumbent:incumbent.id,random:incumbent.scores.random,protocol:digest(plan),
        diagnosticOnly:true,trainingEligible:false,reference,ranking,coverage:audit.validByPhase,
        reconstructionFailures:gate.failures,recorded:audit.recorded,forced:audit.forced,
        value:audit.calibration,nativeRecall:audit.nativeRecall,responses,trials,
        eligibleForFieldEvaluation:eligible,championChanged:false};
    await freeze(dir+'/decision_summary.json',report);
    console.table(trials.map(t=>({attempt:t.attempt,stage:t.stage,wins:t.score.wins,games:t.score.games,
        changed:t.changed,ms:t.p95Ms,valid:t.valid,advance:t.advance})));
}
if (require.main===module) main().catch(e=>{console.error(e);process.exitCode=1;});
module.exports={load};
