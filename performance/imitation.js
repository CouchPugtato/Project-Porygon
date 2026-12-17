'use strict';

const path = require('node:path');
const fs = require('node:fs/promises');
const {execFile} = require('node:child_process');
const {promisify} = require('node:util');
const {acquireRunLock} = require('../tools/counterfactual_rollout');
const {digest,read,publish} = require('../tools/entity_trial');
const {hashFile} = require('../tools/tactical_teacher_smoke');
const {dir:examples} = require('./demonstrations');
const {root,benchmark,frozen,rosters} = require('./decisions');
const {analyze} = require('./decision_report');
const {order} = require('./action_trial');
const {pair} = require('./campaign');
const {train,validate} = require('./run');
const {parallel,resources} = require('./scheduler');

const run = promisify(execFile);
const trainer = path.resolve('build-local/action-tests/entity_imitation.exe');
const executable = path.resolve('build-local/imitation/resident.exe');

async function verified(file) {
    const report = await read(file);
    if (!report || digest(report.state)!==report.checksum) throw Error('invalid manifest '+file);
    return report.state;
}

async function dataset(split) {
    const file = path.join(examples,split+'.jsonl');
    const info = await verified(path.join(examples,split+'.json'));
    if (info.split!==split || info.sha256!==await hashFile(file)) throw Error('changed examples '+split);
    return {...info,file};
}

async function imitate(parent,dir,inputs,deadline) {
    const contract = digest({parent,inputs});
    const output = path.join(dir,parent.seed+'.json');
    const checkpoint = path.join(dir,parent.seed+'.bin');
    if (await read(output)) {
        const cached = await verified(output);
        if (cached.model.contract!==contract || cached.model.sha256!==await hashFile(checkpoint))
            throw Error('incompatible imitation checkpoint');
        return cached.model;
    }
    const {stdout} = await run(trainer,[parent.checkpoint,parent.contract,inputs.train.file,inputs.validation.file,
        checkpoint,contract],{windowsHide:true,timeout:Math.max(1,Math.min(600000,deadline-Date.now()))});
    const rows = stdout.trim().split(/\r?\n/).map(line=>JSON.parse(line));
    const fit = rows.pop();
    const best = rows.find(r=>r.split==='validation' && r.epoch===fit.best_epoch);
    if (!best || !(best.nll<rows[0].nll) || !Number.isFinite(best.full_turn_accuracy) ||
        rows.some(r=>r.labels!==inputs[r.split].decisions || r.games!==inputs[r.split].count))
        throw Error('incomplete imitation fit');
    // the stored counters track reinforcement updates only
    const model = {...parent,checkpoint,contract,sha256:await hashFile(checkpoint),profile:'imitation'};
    await publish(output,{parent,inputs,model,fit,rows});
    console.log('[imitation]',parent.seed,'epoch',best.epoch,'nll',best.nll,'accuracy',best.full_turn_accuracy);
    return model;
}

async function main() {
    const {models,plan} = await frozen();
    const prior = await verified(path.join(root,'run_0480_action_trial/shared/training.json'));
    const teams = plan.stages.at(-1);
    if (prior.variant!==3 || digest(prior.models)!==digest(models) || digest(teams)!==digest(prior.teams))
        throw Error('incompatible reinforcement control');
    const config = {...prior.config,run:'run_0483_imitation',evaluationSeed:348300000};
    validate(config);
    const deadline = Date.now()+config.seconds*1000;
    const inputs = {train:await dataset('train'),validation:await dataset('validation'),trainer:await hashFile(trainer)};
    if (inputs.train.id!==inputs.validation.id || inputs.train.sha256===inputs.validation.sha256)
        throw Error('incompatible demonstration splits');
    const dir = path.join(root,config.run);
    const file = name=>path.join(dir,'ppo',name);
    await fs.mkdir(file(''),{recursive:true});
    const lock = await acquireRunLock(dir);
    try {
        const limits = await resources(config);
        const supervised = await parallel(models,2,limits,deadline,m=>imitate(m,dir,inputs,deadline));
        const hashes = await Promise.all([__filename,executable,...['./run','./action_trial','./resident','./campaign']
            .map(f=>require.resolve(f))].map(hashFile));
        const id = digest({config,supervised,teams,hashes});
        const context = {id,file,config,teams,pair,order:i=>order(teams,i,config.trainingSeed),
            options:{executable,variant:3,mixInference:true}};
        const states = await parallel(supervised,config.seedWorkers,limits,deadline,(m,lane)=>train(context,m,lane));
        const trained = states.map(s=>({...s.model,profile:'imitation_ppo'}));
        await publish(file('training.json'),{id,hashes,config,supervised,trained});
        const evaluation = path.join(dir,'eval');
        await benchmark(evaluation,executable,await rosters(plan,48301),[
            {name:'frozen',models,temperature:1},
            {name:'ppoOnly',models:prior.trained,temperature:1},
            {name:'imitation',models:supervised,temperature:1},
            {name:'imitationPpo',models:trained,temperature:1,reference:'imitation'}
        ],config.evaluationSeed,config.gamesPerOpponent,deadline);
        await analyze(evaluation);
    } finally { await lock.release(); }
}

if (require.main===module) main().catch(e=>{console.error(e);process.exitCode=1;});
module.exports = {imitate,dataset};
