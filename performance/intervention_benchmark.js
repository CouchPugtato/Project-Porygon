'use strict';

const fs=require('node:fs/promises');
const {directory,select,qualifies}=require('./intervention_trial');
const {Branches}=require('./live_search');
const {prior}=require('./rollout_world');
const {WeightedWorlds}=require('./weighted_worlds');
const {InvalidBranch}=require('./rollout_pair');
const {responses}=require('./strategy_leaf');
const {settings}=require('./forecast_player');
const {verified}=require('./native');
const {models}=require('./search_data');
const {signature}=require('./belief_audit');
const {parallel,resources}=require('./scheduler');
const {hashFile}=require('../tools/tactical_teacher_smoke');
const {resume}=require('../tools/entity_scale');
const {publish,digest}=require('../tools/entity_trial');
const {acquireRunLock,seedTuple,inferenceSeed}=require('../tools/counterfactual_rollout');

const dir='models/diagnostics/run_0564_intervention_benchmark';
const mean=xs=>xs.length?xs.reduce((a,b)=>a+b,0)/xs.length:null;

async function panel(pool,runner,problem,index,check) {
    const worlds=new WeightedWorlds(pool,seedTuple(56401,index,3));
    const stats=worlds.update(problem.view,performance.now()+1500);
    if (worlds.worlds.length<8 || stats.effective<4) throw new InvalidBranch('weak replay evidence');
    const rows=[];
    for (const [i,w] of worlds.worlds.entries()) {
        await check();
        runner.response=responses(i);
        const seed=inferenceSeed(56402,index*8+i,4);
        const {scores,reply}=await runner.matched(w,problem,seed,Boolean(i%2),index===0&&i===0);
        if (!reply || scores.some(s=>![0,0.5,1].includes(s))) throw Error('incomplete continuation');
        rows.push({scores,reply,seed,key:w.key,weight:w.weight});
    }
    return {rows,means:problem.commands.map((_,k)=>rows.reduce((s,r)=>s+r.scores[k]*r.weight,0))};
}

function grade(row,problem,first,repeat) {
    const {commands}=problem;
    if (commands[0]!==row.previous || commands[1]!==row.proposed || commands[0]===commands[1])
        throw Error('misaligned replay');
    const best=first.means.reduce((j,s,i)=>s>first.means[j]?i:j,0);
    const gap=repeat.means[best]-repeat.means[0];
    const confirmed=first.means[best]-first.means[0]>=0.125 && gap>=0.125;
    const detail=row.detail;
    return {phase:detail.phase,teams:detail.us+'v'+detail.them,category:row.preference.kind,
        accepted:detail.accepted,extra:!!row.intervention,source:row.preference.source,
        agreement:detail.agreement,confirmed,shortlist:row.preference.shortlist.includes(commands[best]),
        screened:row.preference.screened.includes(commands[best]),best,gap,
        gain:repeat.means[1]-repeat.means[0],playedGain:repeat.means[commands.indexOf(detail.played)]-repeat.means[0]};
}

function summary(samples) {
    const rows=samples.filter(s=>s.grade).map(s=>s.grade);
    const groups={};
    for (const r of rows) {
        for (const key of ['all',r.phase,r.category,r.teams,r.source,r.agreement?'agreement':'disagreement',
            r.accepted?'accepted':'rejected',r.extra?'extra':'other']) (groups[key]??=[]).push(r);
    }
    for (const [key,list] of Object.entries(groups)) {
        const confirmed=list.filter(r=>r.confirmed);
        groups[key]={n:list.length,gain:mean(list.map(r=>r.gain)),playedGain:mean(list.map(r=>r.playedGain)),
            useful:list.filter(r=>r.gain>=0.125).length,harmful:list.filter(r=>r.gain<=-0.125).length,
            opportunities:confirmed.length,shortlistRecall:mean(confirmed.map(r=>+r.shortlist)),
            screenRecall:mean(confirmed.map(r=>+r.screened))};
    }
    return {attempted:samples.length,invalid:samples.length-rows.length,groups};
}

function gate(report,benchmark) {
    const extra=benchmark.groups.extra;
    return qualifies(report) && report.scores.previous.games===384 && report.scores.random.games===192 &&
        report.scores.previous.approximate95[0]>=0.45 && report.scores.random.score>=0.90 &&
        benchmark.attempted>=96 && benchmark.invalid<=0.15*benchmark.attempted &&
        !!extra && extra.n>=32 && extra.gain>0 && extra.useful>extra.harmful;
}

async function run() {
    const plan=await select();
    const report=await verified(directory(plan.id)+'/report.json');
    if (digest(report.plan)!==digest(plan) || report.audit!==digest(await signature()))
        throw Error('incompatible confirmation');
    await fs.mkdir(dir,{recursive:true});
    const lock=await acquireRunLock(dir);
    try {
        const parents=await models(),data=await settings(),pool=await prior();
        const id=digest([await hashFile(__filename),report.id,parents,data.id,pool.hash]);
        const jobs=parents.flatMap((_,i)=>[0,1,2,3].map(b=>({i,b})));
        const samples=await parallel(jobs,2,await resources(require('./trial.json')),Date.now()+7200000,async(job,lane)=>{
            const {i,b}=job;
            const gameFile=directory(plan.id)+'/previous_'+i+'.json';
            const state=await verified(gameFile);
            if (state.id!==digest([report.id,{opponent:'previous',i}]) || state.games.length!==128)
                throw Error('mismatched benchmark games');
            const path=dir+'/'+i+'_'+b+'.json';
            const block=await resume(path,digest([id,job,digest(state)]),{samples:[]});
            const cases=state.games.slice(32*b,32*b+32).filter(g=>g.problem);
            const runner=new Branches(parents[i],data);
            try {
                for (let n=block.samples.length;n<cases.length;n++) {
                    const {problem,records,index,reverse}=cases[n];
                    const key=digest(problem.view);
                    const base=2*(i*128+b*32+n);
                    try {
                        const first=await panel(pool,runner,problem,base,lane.check);
                        const repeat=await panel(pool,runner,problem,base+1,lane.check);
                        const gradeRow=grade(records[problem.turnIndex],problem,first,repeat);
                        block.samples.push({key,index,reverse,grade:gradeRow,first,repeat});
                    } catch (e) {
                        if (!(e instanceof InvalidBranch)) throw e;
                        block.samples.push({key,index,reverse,invalid:e.message});
                    }
                    await publish(path,block);
                }
                console.log('replayed',i,b,block.samples.length);
                return block.samples;
            } finally {await runner.close();}
        });
        const benchmark=summary(samples.flat());
        const passed=gate(report,benchmark);
        await publish(dir+'/report.json',{id,benchmark,passed,scores:report.scores});
        console.log({passed,extra:benchmark.groups.extra,all:benchmark.groups.all});
    } finally {await lock.release();}
}
if (require.main===module) run().catch(e=>{console.error(e.stack);process.exitCode=1;});
module.exports={grade,summary,gate};
