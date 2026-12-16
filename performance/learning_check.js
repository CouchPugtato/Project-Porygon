'use strict';

const fs = require('node:fs/promises');
const path = require('node:path');
const {read, identity, digest, publish} = require('../tools/entity_trial');
const {block} = require('../tools/entity_continuation');
const {resume} = require('../tools/entity_scale');
const {hashFile} = require('../tools/tactical_teacher_smoke');
const {writeJsonAtomic, acquireRunLock} = require('../tools/counterfactual_rollout');
const {train, evaluate, validate} = require('./run');
const {parallel, resources} = require('./scheduler');
const {executable, kernel} = require('./resident');

const base = path.resolve(__dirname, '../models/diagnostics');
const source = name => path.join(base, 'run_0471_entity_diversity_250k', name);
const file = name => path.join(base, 'run_0472_batch_learning', name);

async function checkpoints(original, goal) {
    const stage = block({...original, id: digest(original), file: source}, original.milestones.indexOf(goal));
    const report = await resume(stage.file('report.json'), stage.id, {});
    if (!report.complete || report.models.map(m => m.seed).join() !== '46401,46402,46403')
        throw Error('incomplete parent stage');
    for (const model of report.models) {
        if (model.decisions !== goal || await hashFile(model.checkpoint) !== model.sha256)
            throw Error('invalid checkpoint ' + model.checkpoint);
    }
    return report.models;
}

async function engine() {
    const {hashes} = await identity();
    for (const name of [executable,kernel,__filename,require.resolve('./run'),require.resolve('./resident'),
        require.resolve('./scheduler'),require.resolve('../tools/entity_teams'),require.resolve('../tools/entity_scale'),
        require.resolve('../tools/entity_confirmation'),require.resolve('../tools/entity_continuation')])
        hashes[path.basename(name)] = await hashFile(name);
    return hashes;
}

async function freeze(file, plan) {
    const previous = await read(file('plan.json'));
    if (previous && digest(previous) !== digest(plan)) throw Error('experiment identity changed');
    if (!previous) await writeJsonAtomic(file('plan.json'), plan);
    return {...plan, file, id: digest(plan)};
}

function choose(summary, margin) {
    return ['random','tactical'].every(key => summary[key].interval?.low > -margin &&
        summary[key].trained_vs_parent.gain > -margin) ? 2 : 1;
}

async function run() {
    const original = await read(source('plan.json'));
    const config = {...await read(path.join(__dirname,'trial.json')), run: 'run_0472_batch_learning',
        decisions: 5000, tacticalPercent: 30, gamesPerOpponent: 336, snapshotBatches: 16,
        trainingSeed: 84100000, evaluationSeed: 89100000, seedWorkers: 3, evaluationWorkers: 4, seconds: 6900};
    validate(config);
    const plan = await freeze(file, {config, hashes: await engine(), parents: await checkpoints(original,250000),
        teams: [...original.stages.at(-1).teams,...original.teams.slice(16)], margin: 0.05,
        rule: 'both paired lower bounds above negative margin and neither batched score down five points from parent',
        batches: [1,2], promotion: false});
    const deadline = Date.now() + config.seconds * 1000;
    const limits = await resources(config);
    const jobs = plan.parents.map(model => ({model,label:'parent'}));
    for (const batch of plan.batches) {
        const ctx = {...plan, config: {...config,batch}, id: digest([plan.id,batch]), file: name => file(batch + '_' + name)};
        const states = await parallel(plan.parents, config.seedWorkers, limits, deadline, (p,lane) => train(ctx,p,lane));
        for (const state of states) jobs.push({model: state.model,label: batch === 1 ? 'initial' : 'trained'});
    }
    const summary = await evaluate(plan,jobs,limits,deadline);
    const report = {id:plan.id,summary,batch:choose(summary,plan.margin)};
    await publish(file('result.json'),report);
    console.log(JSON.stringify(report));
}

async function locked(file, work) {
    await fs.mkdir(file(''), {recursive:true});
    const lock = await acquireRunLock(file(''));
    try { await work(); } finally { await lock.release(); }
}

if (require.main === module) locked(file,run).catch(error => {console.error(error);process.exitCode = 1;});
module.exports = {base,source,file,engine,checkpoints,freeze,choose,locked};
