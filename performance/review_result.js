'use strict';

const {verified}=require('./native');
const {freeze}=require('./matched_scale');
const {assess,adaptive}=require('./review_match');
const {schedule,opponents}=require('./decision_suite');
const {estimate}=require('./rollout_report');
const {digest}=require('../tools/entity_trial');
const {dir}=require('./rebuild_trial');

async function check(plan,stage,opponent='champion') {
    const {attempt,base,dir}=plan.trial;
    const path=dir+'/'+attempt+'_'+stage+'_'+opponent;
    const report=await verified(path+'/report.json');
    if (report.protocol!==digest(plan)||report.stage!==stage||report.opponent!==opponent||report.attempt!==attempt)
        throw Error('different review protocol');
    const draws=schedule(stage,opponent,attempt,base);
    const games=[];
    for (let k=0;k<Math.ceil(draws.length/24);k++) {
        for (let lane=0;lane<3;lane++) {
            const block=await verified(path+'/'+k+'_'+lane+'.json');
            if (block.id!==digest([report.id,k,lane])) throw Error('wrong review block');
            games.push(...block.games);
        }
    }
    games.sort((a,b)=>a.index-b.index||a.reverse-b.reverse||a.lane-b.lane);
    const result=assess(games,stage,opponent,attempt,base);
    for (const key of Object.keys(result)) {
        if (digest(result[key])!==digest(report[key])) throw Error('inconsistent review result '+key);
    }
    const rate=(fn,i)=>estimate(games.filter(g=>fn(g)===i).map(g=>g.score)).value;
    const reviews=games.flatMap(g=>g.records.map(r=>r.review).filter(Boolean));
    const late=reviews.filter(r=>r.late);
    return {source:digest(report),stage,opponent,valid:result.valid,advance:result.advance,score:result.score,
        wins:games.filter(g=>g.score===1).length,draws:games.filter(g=>g.score===0.5).length,
        byLane:[0,1,2].map(i=>rate(g=>g.lane,i)),bySide:[0,1].map(i=>rate(g=>g.index%2^Number(g.reverse),i)),
        p95Ms:result.stats.p95Ms,meanMs:result.stats.meanMs,controlMeanMs:result.control?.meanMs??null,
        changes:result.changed,lateReviews:late.length,lateChanges:late.filter(r=>r.reason==='changed').length};
}

async function run() {
    const plan=await verified(adaptive.dir+'/plan.json');
    const champion=await verified('models/diagnostics/run_0563_live_search_guarded/report.json');
    const audits=await Promise.all(['saved','fresh'].map(stage=>verified(dir+'/'+stage+'.json')));
    if (digest(plan.trial)!==digest(adaptive)||champion.id!==plan.champion||
        audits.some((audit,i)=>digest(audit)!==plan.audits[i])) throw Error('different benchmark sources');
    const screen=await check(plan,'screen');
    const confirm=await check(plan,'confirm');
    const field={};
    for (const opponent of opponents) field[opponent]=await check(plan,'field',opponent);
    const report={trial:adaptive,protocol:digest(plan),incumbent:champion.id,incumbentRandom:champion.scores.random,
        audits,screen,confirm,field,confirmed:screen.advance&&confirm.advance&&Object.values(field).every(r=>r.valid),
        trainingEligible:false,defaultsChanged:false};
    await freeze(adaptive.dir+'/verified_result.json',report);
    console.log(report.confirmed,confirm,field.random.wins,field.random.draws);
}
if (require.main===module) run().catch(e=>{console.error(e.stack);process.exitCode=1;});
module.exports={check};
