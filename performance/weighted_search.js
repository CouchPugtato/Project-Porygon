'use strict';

const {InvalidBranch}=require('./rollout_pair');
const {inferenceSeed}=require('../tools/counterfactual_rollout');
const {observeBeliefs}=require('../tools/belief_state');

function choose(rows,reference) {
    const total=rows.reduce((s,r)=>s+r.weight,0);
    const n=total*total/rows.reduce((s,r)=>s+r.weight*r.weight,0);
    const means=rows[0].scores.map((_,i)=>rows.reduce((s,r)=>s+r.weight*r.scores[i],0)/total);
    const winner=means.reduce((i,v,j)=>v>means[i]?j:i,reference);
    const gain=means[winner]-means[reference];
    const variance=rows.reduce((s,r)=>s+r.weight*(r.scores[winner]-r.scores[reference]-gain)**2,0)/total;
    const error=Math.sqrt(variance/Math.max(1,n-1));
    return {means,n,gain,error,choice:n>=3 && gain>0.025+1.5*error?winner:reference};
}

async function weightedSearch(runners,beliefs,view,options,config,deadline,record,reference) {
    const original=await searchTurn(runners,beliefs,view,options,config,deadline,record,reference);
    if (!config?.review || typeof original!=='number' && original!=='agreement retained') return original;
    const played=typeof original==='number'?original:reference;
    const choice=await config.review(runners,view,options,config,deadline,record,played);
    return choice===played?original:choice;
}

async function searchTurn(runners,beliefs,view,options,config,deadline,record,reference) {
    const {needsMore,responses}=require('./strategy_leaf');
    const worlds=beliefs.worlds;
    if (worlds.length<4 || beliefs.stats.effective<3) {
        if (config?.advice && options?.proposal) {
            record.preference=options.proposal;
            record.proposed=options.commands[options.proposal.alternative];
        }
        return 'weak evidence';
    }
    const ranked=options.scores.slice(0,5).map((v,i)=>i).sort((a,b)=>options.scores[b]-options.scores[a]);
    const spread=options.scores[reference]-options.scores[ranked.at(-1)];
    const {advice,blend}=require('./preference_search');
    const prior=config.preference && !record.agreement?advice(config.preference,view,options,ranked,reference):null;
    const tip=options.proposal??prior;
    if (options.proposal) {
        record.proposed=options.commands[tip.alternative];
        record.previous=record.tactical;
    }
    if (tip) record.preference=tip;
    if (record.agreement && !tip?.override) return 'agreement retained';
    if (spread<0.005 && !tip?.override && !prior?.override) return 'equivalent';
    const gap=options.scores[reference]-options.scores[ranked[1]];
    const late=observeBeliefs(view).opponent.pokemon.filter(m=>m.fainted).length>=3;
    const cap=config.advice?.adaptive && tip?.override?Math.min(8,worlds.length):config.preference?(tip?.override?Math.min(worlds.length,config.rollouts):4):gap>0.12?4:config.adaptive?Math.min(config.rollouts,worlds.length):config.rollouts;
    const ids=[reference,...ranked.filter(i=>i!==reference).slice(0,gap<0.05?2:1)];
    if (prior?.override && !ids.includes(prior.alternative)) ids.push(prior.alternative);
    const original=ids.slice();
    if (tip?.override && !ids.includes(tip.alternative)) ids.push(tip.alternative);
    if (config.advice?.learned && tip?.override && ids.indexOf(tip.alternative)>1) {
        ids.splice(ids.indexOf(tip.alternative),1);
        ids.splice(1,0,tip.alternative);
    }
    const commands=ids.map(i=>options.commands[i]);
    const rows=[];
    record.depth=late?4:gap<0.05?2:1;
    if (config.net) Object.assign(record,{cacheHits:0,extensions:0,replies:[]});
    for (const runner of runners) {
        runner.horizon=record.depth;
        runner.record=record;
        runner.extend=config.extend && record.depth<4;
    }
    const started=performance.now();
    for (let n=0;n<cap;n+=runners.length) {
        await config.check();
        if (performance.now()>=deadline) break;
        const jobs=runners.slice(0,cap-n).map(async(runner,i)=>{
            runner.response=config.responses?responses(n+i):undefined;
            const world=worlds[(n+i)%worlds.length];
            const seed=inferenceSeed(config.seed,record.index*64+n+i,7);
            const result=await runner.matched(world,{view,commands},seed,Boolean((n+i)%2));
            if (config.net) record.replies[n+i]=result.reply;
            return {weight:world.weight,scores:result.scores};
        });
        const results=await Promise.allSettled(jobs);
        for (const result of results) if (result.status==='rejected' && !(result.reason instanceof InvalidBranch))
            throw result.reason;
        if (results.some(r=>r.status==='rejected')) return 'invalid branch';
        rows.push(...results.map(r=>r.value));
        record.rollouts=rows.length;
        if (config.advice?.adaptive && rows.length===4 && !config.advice.extend(tip,rows,ids)) break;
        if (config.adaptive && rows.length===4 && !needsMore(rows)) break;
        if (rows.length>=4 && (performance.now()-started)*runners.length/rows.length+performance.now()>deadline) break;
    }
    if (rows.length<4 || performance.now()>deadline) return 'deadline';
    const decision=choose(rows,0);
    record.estimate=decision;
    let choice=blend(decision,ids,tip);
    if (options.proposal) {
        const restricted=choose(rows.map(r=>({...r,scores:original.map(id=>r.scores[ids.indexOf(id)])})),0);
        if (!record.agreement && (spread>=0.005 || prior?.override)) {
            record.previous=options.commands[original[blend(restricted,original,prior)]];
        }
        record.simulated=commands;
        choice=require('./interventions').integrate(decision,ids,tip,reference);
        if (config.advice) choice=config.advice.choose(decision,ids,tip,choice);
        if (record.agreement && ids[choice]!==tip.alternative) choice=0;
        record.intervention=tip.override && ids[choice]===tip.alternative && commands[choice]!==record.previous;
    }
    if (tip) record.preferenceChanged=choice!==decision.choice && choice!==0;
    return ids[choice];
}
module.exports={choose,weightedSearch};

