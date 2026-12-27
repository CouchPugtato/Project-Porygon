'use strict';

const {encoder}=require('./preference_features');
const {train,compare}=require('./preference_model');
const {wilson,estimate}=require('./rollout_report');
const {canonical}=require('./expanded_actions');
const {observeBeliefs}=require('../tools/belief_state');

const firstIndex=18000000;
const split=i=>['validation','holdout'][Math.floor((i-firstIndex)/12)%5]??'train';

function eligible(view) {
    return view.phase==='move'&&view.request.active.length===2&&
        view.request.side.pokemon.slice(0,2).every(p=>!p.condition.endsWith('fnt'))&&
        observeBeliefs(view).opponent.pokemon.filter(p=>p.active_slots.length&&!p.fainted).length===2;
}

function features(view,commands) {
    if (!eligible(view)||commands.some(c=>!c.includes(',')||c.includes('pass'))) return null;
    const encode=encoder(view);
    // the learner sees no search values or hidden opponent moves
    return commands.map(c=>encode(c,Array(10).fill(0)).slice(9));
}

function label(first,second,tests) {
    const winner=first.rank[0].command;
    if (second.rank[0].command!==winner||tests.length!==2) return null;
    const [a,b]=tests[0].actions;
    if (a===b||![a,b].includes(winner)) return null;
    const sign=winner===b?1:-1;
    const margin=block=>block.rank.find(r=>r.command===b).value-block.rank.find(r=>r.command===a).value;
    if (!(sign*margin(second)>=0.05)) return null;
    const seen=new Set();
    for (const block of [first,second,...tests]) {
        if (block.rows.length!==8||!(block.effective>=4)) return null;
        for (const r of block.rows) {
            if (!Number.isInteger(r.seed)||seen.has(r.seed)||!r.world) return null;
            seen.add(r.seed);
        }
    }
    for (const block of tests) {
        if (block.actions.length!==2||block.actions[0]!==a||block.actions[1]!==b||
            block.rows.some(r=>r.scores.length!==2||r.scores.some(s=>![0,0.5,1].includes(s)))) return null;
    }
    const gains=tests.map(margin);
    if (!gains.every(g=>sign*g>0)) return null;
    return {first:gains[0],repeat:gains[1],confirmed:true};
}

function score(model,rows) {
    const predictions=rows.map(r=>compare(model,r));
    const outcomes=rows.map((r,i)=>Math.sign(predictions[i].gap)*r.label.repeat);
    const ranking=wilson(outcomes.filter(x=>x>0).length,rows.length);
    const gain=estimate(rows.map((r,i)=>predictions[i].gap>predictions[i].spread?r.label.repeat:0));
    return {ranking,gain,passed:!!ranking&&ranking.interval[0]>0.5&&gain.approximate95?.[0]>0};
}

function fit(rows) {
    const seen=new Set(),groups={train:[],validation:[],holdout:[]};
    for (const row of rows) {
        if (!Number.isInteger(row.i)||row.i<firstIndex||row.seed!==573000000+10*row.i||
            row.source!=='independent_search_teacher'||seen.has(row.seed)||row.split!==split(row.i))
            throw Error('untrusted training position');
        seen.add(row.seed);
        if (row.label) groups[row.split].push(row);
    }
    const counts=Object.fromEntries(Object.entries(groups).map(([k,r])=>[k,r.length]));
    if (counts.train<128||counts.validation<32||counts.holdout<32) return {counts,passed:false,reason:'insufficient confirmed pairs'};
    if (![1,-1].every(sign=>groups.train.some(r=>sign*r.label.first>=3/8)))
        return {counts,passed:false,reason:'insufficient action contrast'};
    const model=train(groups.train,'curriculum',57801);
    const validation=score(model,groups.validation);
    if (!validation.passed) return {counts,validation,passed:false,reason:'validation'};
    const holdout=score(model,groups.holdout);
    return {counts,validation,holdout,passed:holdout.passed,model:holdout.passed?model:null};
}

function shortlist(model,view,commands) {
    const unique=[...new Map(commands.map(c=>[canonical(c),c])).values()];
    const actions=features(view,unique);
    if (!actions) return null;
    const ranked=actions.slice(1).map((x,j)=>{
        const {gap,spread}=compare(model,{actions:[actions[0],x]});
        return {command:unique[j+1],value:gap-spread};
    }).sort((a,b)=>b.value-a.value);
    return ranked[0]?.value>0?[unique[0],...ranked.slice(0,3).map(r=>r.command)]:null;
}

module.exports={firstIndex,split,features,eligible,label,fit,shortlist};
