'use strict';

const fs = require('node:fs/promises');
const path = require('node:path');
const {benchmark,frozen,rosters,root} = require('./decisions');
const {pair} = require('./campaign');
const {train,validate} = require('./run');
const {shuffle} = require('./rosters');
const {parallel,resources} = require('./scheduler');
const {hashFile} = require('../tools/tactical_teacher_smoke');
const {acquireRunLock} = require('../tools/counterfactual_rollout');
const {digest,publish} = require('../tools/entity_trial');

function order(teams,index,seed) {
    const [actor] = pair(index);
    const list = teams.slice();
    // both sides of the same matchup see the same move permutation
    list[actor] = teams[actor].map((p,i)=>({...p,moves:shuffle(p.moves,
        (seed ^ Math.imul(1+Math.floor(index/2),2654435761) ^ Math.imul(1+i,2246822519)) >>> 0)}));
    return list;
}

async function main() {
    const config = {...require('./trial.json'),run:'run_0480_action_trial',decisions:5000,trainingSeed:248000000,
        evaluationSeed:348000000,batch:2,seedWorkers:3,snapshotBatches:16,tacticalPercent:30,
        gamesPerOpponent:128,seconds:7200};
    validate(config);
    const deadline = Date.now()+config.seconds*1000;
    const dir = path.join(root,config.run);
    const executable = path.resolve('build-local/decisions/resident.exe');
    const {models,plan} = await frozen();
    const teams = plan.stages.at(-1);
    const limits = await resources(config);
    const evaluation = await rosters(plan,48001);
    const hashes = await Promise.all([__filename,executable,...['./resident','./campaign','./run','./rosters','./decisions']
        .map(f=>require.resolve(f))].map(hashFile));
    const names = ['control','mechanics','residual','shared'];
    await fs.mkdir(dir,{recursive:true});
    const lock = await acquireRunLock(dir);
    try {
        const profiles = [];
        for (const [variant,name] of names.entries()) {
            const file = f=>path.join(dir,name,f);
            await fs.mkdir(file(''),{recursive:true});
            const id = digest({hashes,config,teams,models,variant});
            const context = {config,teams,pair,file,id,options:{variant,executable,mixInference:true},
                order:index=>order(teams,index,config.trainingSeed)};
            console.log('[actions]',name);
            const states = await parallel(models,config.seedWorkers,limits,deadline,(m,lane)=>train(context,m,lane));
            const trained = states.map(s=>s.model);
            await publish(file('training.json'),{id,config,hashes,variant,trained,models,teams});
            profiles.push({name,models:trained,temperature:1});
        }
        const reversed = profiles.map(p=>({...p,name:p.name+'Reversed',reverse:true,reference:p.name}));
        await benchmark(path.join(dir,'eval'),executable,evaluation,[...profiles,...reversed],
            config.evaluationSeed,config.gamesPerOpponent,deadline);
    } finally { await lock.release(); }
}

if (require.main === module) main().catch(e=>{console.error(e);process.exitCode=1;});
module.exports = {order};
