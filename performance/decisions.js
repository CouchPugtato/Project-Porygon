'use strict';

const fs = require('node:fs/promises');
const path = require('node:path');
const {TeamValidator} = require('../external/pokemon-showdown/dist/sim/team-validator');
const {Dex} = require('../external/pokemon-showdown/dist/sim');
const {hashFile} = require('../tools/tactical_teacher_smoke');
const {resume} = require('../tools/entity_scale');
const {publish, digest, read} = require('../tools/entity_trial');
const {acquireRunLock,mix32} = require('../tools/counterfactual_rollout');
const {Resident,teacher} = require('./resident');
const {parallel,resources} = require('./scheduler');
const {shuffle} = require('./rosters');
const {opening} = require('./probes');
const root = path.resolve(__dirname,'../models/diagnostics');
const source = path.join(root,'run_0473_entity_500k');
const config = require('./trial.json');

async function frozen() {
    const report = await read(path.join(source,'500000_report.json'));
    const models = report.state.models;
    if (digest(report.state) !== report.checksum || models.length !== 3) throw Error('invalid frozen report');
    for (const m of models)
        if (m.decisions !== 500000 || await hashFile(m.checkpoint) !== m.sha256) throw Error('changed parent');
    return {models,plan:await read(path.join(source,'plan.json'))};
}

async function rosters(plan,seed) {
    const prior = await read(path.join(root,'run_0471_entity_diversity_250k/plan.json'));
    const species = p => Dex.species.get(p.species).num;
    const seen = new Set(plan.stages.flat(2).map(species));
    const pool = new Map();
    for (const p of [...plan.evaluation.slice(16,32),...prior.teams.slice(24,32)].flat()) {
        if (seen.has(species(p))) throw Error('training overlap ' + p.species);
        pool.set(species(p),p);
    }
    const validator = new TeamValidator('gen9doublesou');
    const teams = [];
    if (pool.size !== 48) throw Error('unexpected species count');
    let members;
    for (let i=0; i<32; i++) {
        if (i%8 === 0) members = shuffle([...pool.values()],mix32(seed+i));
        const team = members.splice(0,6);
        const errors = validator.validateTeam(structuredClone(team));
        if (errors) throw Error(errors.join('\n'));
        teams.push(team);
    }
    return teams;
}

function summarize(games) {
    const audit = {};
    for (const g of games) {
        for (const [key,value] of Object.entries(g.audit))
            if (key !== 'choices') audit[key] = (audit[key] ?? 0) + value;
    }
    const wins = games.filter(g=>g.result === 'win').length;
    const draws = games.filter(g=>g.result === 'draw').length;
    return {games:games.length,wins,draws,score:(wins+draws/2)/games.length,audit};
}

async function benchmark(dir,executable,teams,profiles,seed,count,deadline) {
    await fs.mkdir(dir,{recursive:true});
    const identity = digest([teams,seed,count,await hashFile(executable),await hashFile(teacher),
        await hashFile(require.resolve('./resident')),await hashFile(require.resolve('../tools/counterfactual_rollout')),
        await hashFile(__filename),await hashFile(require.resolve('./probes'))]);
    const jobs = [];
    for (const profile of profiles)
        for (const opponent of profile.reverse ? ['random'] : ['random','tactical'])
            for (const model of profile.models) jobs.push({profile,opponent,model});
    let done = 0;
    const shards = await parallel(jobs,4,await resources(config),deadline,async ({profile,model,opponent},lane)=>{
        const file = path.join(dir,[profile.name,opponent,model.seed].join('_')+'.json');
        const state = await resume(file,digest([identity,profile,model,opponent]),{games:[]});
        if (await hashFile(model.checkpoint) !== model.sha256) throw Error('changed model');
        const worker = new Resident(model,1,'cpu',null,{executable,temperature:profile.temperature,audit:opening,mixInference:true});
        try {
            await worker.receive(-1,'ready');
            for (let index=state.games.length; index<count; index++) {
                await lane.check();
                const i = Math.floor(index/2)%teams.length;
                const j = (i+1+Math.floor(index/(2*teams.length)))%teams.length;
                const assigned = teams.slice();
                if (profile.reverse) assigned[i] = teams[i].map(p=>({...p,moves:[...p.moves].reverse()}));
                const game = await worker.game(0,assigned,'development',seed+model.seed*100,index,opponent,null,[i,j]);
                const result = game.result.result;
                if (!['win','draw','loss'].includes(result)) throw Error('bad outcome '+result);
                state.games.push({index,result,audit:game.audit,teams:game.teams,seed:game.seed,model:model.seed});
                if ((index+1)%16 === 0 || index+1 === count) await publish(file,state);
            }
        } finally { await worker.close(); }
        console.log(++done+'/'+jobs.length,profile.name,opponent,model.seed,summarize(state.games).score);
        return {name:profile.name,opponent,games:state.games};
    });
    const results = {};
    const rows = (name,opponent) => shards.filter(s=>s.name===name && s.opponent===opponent).flatMap(s=>s.games);
    for (const {name,reverse,reference} of profiles) {
        results[name] = {};
        for (const opponent of reverse ? ['random'] : ['random','tactical']) {
            const games = rows(name,opponent);
            results[name][opponent] = summarize(games);
            if (reverse) {
                const baseline = rows(reference ?? profileReference(name),opponent);
                results[name].changed = games.filter((g,i)=>digest(g.audit.choices)!==digest(baseline[i].audit.choices)).length;
            }
        }
    }
    await publish(path.join(dir,'report.json'),{identity,profiles,seed,count,teams,results});
    for (const [key,r] of Object.entries(results)) console.log(key,r.random.score,r.tactical?.score,r.changed);
    return results;
}

function profileReference(name) {
    return name === 'sampleReversed' ? 't1' : 'greedy';
}

async function frozenTrial(name,seed,count,profiles,plan) {
    const dir = path.join(root,name);
    await fs.mkdir(dir,{recursive:true});
    const lock = await acquireRunLock(dir);
    try {
        const teams = await rosters(plan,seed);
        await benchmark(dir,path.resolve('build-local/decisions/resident.exe'),teams,profiles,seed*1000,count,Date.now()+3600000);
    } finally { await lock.release(); }
}

async function confirm() {
    const {plan,models} = await frozen();
    const profiles = [{name:'t1',temperature:1,models},{name:'greedy',temperature:0,models},
        {name:'reversed',temperature:0,models,reverse:true},{name:'sampleReversed',temperature:1,models,reverse:true}];
    await frozenTrial('run_0479_order',47901,128,profiles,plan);
}

async function screen() {
    const {plan,models} = await frozen();
    const profiles = [1,0.75,0.5,0.25,0].map(temperature=>({name:temperature?'t'+temperature:'greedy',temperature,models}));
    profiles.push({name:'reversed',temperature:0,models,reverse:true});
    await frozenTrial('run_0478_temperature',47801,64,profiles,plan);
}

if (require.main === module) (process.argv[2] === 'confirm' ? confirm() : screen()).catch(e=>{ console.error(e); process.exitCode=1; });
module.exports = {benchmark,frozen,rosters,root,summarize};
