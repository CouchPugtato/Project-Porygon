'use strict';

const path = require('node:path');
const {digest,read,publish} = require('../tools/entity_trial');
const {summarize} = require('./decisions');

function points(result) {
    if (result === 'draw') return 0.5;
    if (result === 'win') return 1;
    if (result === 'loss') return 0;
    throw Error('unknown result');
}

// keep repeated opponents and side swaps for the same candidate roster together
function paired(rows,control) {
    if (rows.length !== control.length || !rows.length) throw Error('unpaired games');
    const groups = new Map();
    const differences = {};
    const seen = new Set();
    for (const [i,g] of rows.entries()) {
        const other = control[i];
        const key = [g.model,g.index].join('/');
        if (seen.has(key) || g.seed !== other.seed || g.model !== other.model || g.index !== other.index ||
            digest(g.teams) !== digest(other.teams)) throw Error('mismatched games');
        seen.add(key);
        const team = g.teams[g.index%2];
        const values = groups.get(team) ?? [];
        const gain = points(g.result)-points(other.result);
        values.push(gain);
        groups.set(team,values);
        (differences[g.model] ??= []).push(gain);
    }
    const mean = a=>a.reduce((n,x)=>n+x,0)/a.length;
    const blocks = [...groups.values()];
    if (blocks.length !== 32 || blocks.some(g=>g.length !== blocks[0].length)) throw Error('uneven roster coverage');
    const gains = blocks.map(mean);
    const gain = mean(gains);
    const margin = 2.04*Math.sqrt(mean(gains.map(x=>(x-gain)**2))/(gains.length-1));
    return {gain,rosters:gains.length,approximate95:[gain-margin,gain+margin],
        perSeed:Object.fromEntries(Object.entries(differences).map(([k,v])=>[k,mean(v)]))};
}

async function verified(file) {
    const saved = await read(file);
    if (!saved || saved.checksum !== digest(saved.state)) throw Error('invalid report '+file);
    return saved.state;
}

async function analyze(dir) {
    const report = await verified(path.join(dir,'report.json'));
    const data = new Map();
    const output = {};
    for (const profile of report.profiles) {
        const {name,models,reverse} = profile;
        for (const opponent of reverse ? ['random'] : ['random','tactical']) {
            const rows = [];
            for (const model of models) {
                const shard = await verified(path.join(dir,[name,opponent,model.seed].join('_')+'.json'));
                if (shard.id !== digest([report.identity,profile,model,opponent]) || shard.games.length !== report.count ||
                    shard.games.some((g,i)=>g.index!==i || g.model!==model.seed)) throw Error('wrong shard');
                rows.push(...shard.games);
            }
            const key = name+'/'+opponent;
            const summary = summarize(rows);
            if (digest(summary) !== digest(report.results[name][opponent])) throw Error('summary mismatch');
            data.set(key,rows);
            const base = profile.reference ?? (reverse ? (name === 'sampleReversed' ? 't1' : 'greedy') : report.profiles[0].name);
            const reference = base+'/'+opponent;
            const comparison = paired(rows,data.get(reference));
            output[key] = {reference,...summary,...comparison};
            console.log(key,summary.wins+'/'+summary.games,'draws',summary.draws,'gain',comparison.gain.toFixed(3),
                comparison.approximate95.map(x=>x.toFixed(3)).join(' to '));
        }
    }
    await publish(path.join(dir,'paired.json'),{identity:report.identity,output});
    return output;
}

// compare the ranking learned by the fresh head against the continued positional decoder
async function ranking(dir) {
    const {benchmark,rosters,frozen} = require('./decisions');
    const {acquireRunLock} = require('../tools/counterfactual_rollout');
    const {plan} = await frozen();
    const control = await verified(path.join(dir,'control/training.json'));
    const shared = await verified(path.join(dir,'shared/training.json'));
    if (shared.variant !== 3 || control.variant !== 0 ||
        digest([control.models,control.hashes,control.config]) !== digest([shared.models,shared.hashes,shared.config]))
        throw Error('incompatible training arms');
    const executable = path.resolve('build-local/decisions/resident.exe');
    const {hashFile} = require('../tools/tactical_teacher_smoke');
    if (await hashFile(executable) !== control.hashes[1]) throw Error('changed evaluator');
    const output = path.join(dir,'ranking');
    const lock = await acquireRunLock(dir);
    try {
        await benchmark(output,executable,await rosters(plan,48101),[
            {name:'control',models:control.trained,temperature:0},
            {name:'shared',models:shared.trained,temperature:0},
            {name:'sharedReversed',models:shared.trained,temperature:0,reverse:true,reference:'shared'}
        ],348100000,64,Date.now()+3600000);
        await analyze(output);
    } finally { await lock.release(); }
}

if (require.main === module) (process.argv[3] === 'ranking' ? ranking : analyze)(process.argv[2]).catch(e=>{console.error(e);process.exitCode=1;});
module.exports = {paired,analyze};
