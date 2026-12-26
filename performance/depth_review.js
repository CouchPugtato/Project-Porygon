'use strict';

const {inferenceSeed,seedTuple}=require('../tools/counterfactual_rollout');
const {responses}=require('./strategy_leaf');
const {WeightedWorlds}=require('./weighted_worlds');
const {InvalidBranch}=require('./rollout_pair');
const {order}=require('./decision_audit');
const {canonical}=require('./expanded_actions');

function selection(options,record,played,limit) {
    const commands=new Map();
    const add=c=>{if (c&&!commands.has(canonical(c))) commands.set(canonical(c),c);};
    add(played);
    for (const cmd of record.simulated??[]) add(cmd);
    for (const cmd of options.commands.slice(0,5)) add(cmd);
    for (const cmd of options.proposal?.screened??[]) add(cmd);
    return [...commands.values()].slice(0,limit);
}

function accept(first,second,played) {
    if (first[0].command===played||first[0].command!==second[0].command) return played;
    const reference=second.find(r=>r.command===played);
    if (!reference||second[0].value-reference.value<0.05) return played;
    return second[0].command;
}

function reviewer(pool,settings) {
    let count=0;
    return async function review(runners,view,options,config,deadline,record,original) {
        if (count>=settings.limit||view.phase!=='move'||record.worlds<4||record.update.effective<3||
            deadline-performance.now()<500) return original;
        const played=options.commands[original];
        const actions=selection(options,record,played,settings.width);
        if (actions.length<2) return original;
        const evidence=record.review={played,candidates:actions.length,reason:'pending',branches:0};
        count++;
        const seed=inferenceSeed(config.seed,record.index,71);
        async function batch(commands,group) {
            const beliefs=new WeightedWorlds(pool,seedTuple(seed,group,8));
            const stats=beliefs.update(view,Math.min(performance.now()+config.rebuildMs,deadline));
            if (beliefs.worlds.length<settings.samples||stats.effective<4) throw new InvalidBranch('weak evidence');
            const rows=[];
            for (let n=0;n<settings.samples;n+=runners.length) {
                await config.check();
                if (performance.now()>=deadline) throw new InvalidBranch('review deadline');
                const jobs=runners.slice(0,settings.samples-n).map(async(runner,i)=>{
                    const j=n+i;
                    const world=beliefs.worlds[j];
                    runner.horizon=group?4:2;
                    runner.extend=false;
                    runner.response=responses(j+group);
                    runner.record=record;
                    const rng=inferenceSeed(seed,group*8+j,9);
                    const result=await runner.matched(world,{view,commands},rng,!!(j%2));
                    return {weight:world.weight,scores:result.scores};
                });
                const results=await Promise.allSettled(jobs);
                for (const r of results) if (r.status==='rejected'&&!(r.reason instanceof InvalidBranch)) throw r.reason;
                for (const r of results) {
                    if (r.status==='rejected') throw r.reason;
                    rows.push(r.value);
                    evidence.branches+=commands.length;
                }
            }
            if (performance.now()>deadline) throw new InvalidBranch('review deadline');
            return order(rows,commands);
        }
        try {
            record.cacheHits??=0;
            const first=await batch(actions,0);
            if (first[0].command===played) {
                evidence.reason='incumbent preferred';
                return original;
            }
            const finalists=[played,...first.filter(r=>r.command!==played).slice(0,3).map(r=>r.command)];
            const second=await batch(finalists,1);
            const choice=accept(first,second,played);
            evidence.reason=choice===played?'unconfirmed':'changed';
            if (choice===played) return original;
            if (!options.commands.includes(choice)) options.commands.push(choice);
            return options.commands.indexOf(choice);
        } catch(e) {
            if (!(e instanceof InvalidBranch)) throw e;
            evidence.reason=e.message;
            return original;
        }
    };
}

module.exports={reviewer,selection,accept};
