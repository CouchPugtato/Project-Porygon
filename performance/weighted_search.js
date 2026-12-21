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
    const {needsMore,responses}=require('./strategy_leaf');
    const worlds=beliefs.worlds;
    if (worlds.length<4 || beliefs.stats.effective<3) return 'weak evidence';
    const ranked=options.scores.map((v,i)=>i).sort((a,b)=>options.scores[b]-options.scores[a]);
    const spread=options.scores[reference]-options.scores[ranked.at(-1)];
    const {advice,blend}=require('./preference_search');
    const tip=config.preference?advice(config.preference,view,options,ranked,reference):null;
    if (tip) record.preference=tip;
    if (spread<0.005 && !tip?.override) return 'equivalent';
    const gap=options.scores[reference]-options.scores[ranked[1]];
    const late=observeBeliefs(view).opponent.pokemon.filter(m=>m.fainted).length>=3;
    const cap=config.preference?(tip?.override?Math.min(worlds.length,config.rollouts):4):gap>0.12?4:config.adaptive?Math.min(config.rollouts,worlds.length):config.rollouts;
    const ids=[reference,...ranked.filter(i=>i!==reference).slice(0,gap<0.05?2:1)];
    if (tip?.override && !ids.includes(tip.alternative)) ids.push(tip.alternative);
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
        if (config.adaptive && rows.length===4 && !needsMore(rows)) break;
        if (rows.length>=4 && (performance.now()-started)*runners.length/rows.length+performance.now()>deadline) break;
    }
    if (rows.length<4 || performance.now()>deadline) return 'deadline';
    const decision=choose(rows,0);
    record.estimate=decision;
    const choice=blend(decision,ids,tip);
    if (tip) record.preferenceChanged=choice!==decision.choice;
    return ids[choice];
}
module.exports={choose,weightedSearch};

