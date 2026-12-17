'use strict';

const path=require('node:path');
const fs=require('node:fs/promises');
const {Resident,teacher}=require('./resident');
const {verified}=require('./native');
const {parallel,resources}=require('./scheduler');
const {digest,publish}=require('../tools/entity_trial');
const {hashFile}=require('../tools/tactical_teacher_smoke');
const {acquireRunLock}=require('../tools/counterfactual_rollout');
const {resume}=require('../tools/entity_scale');

const root='models/diagnostics/run_0491_position_data';
const executable='build-local/native-rl/resident.exe';

async function models() {
    const {challenger}=await verified('models/diagnostics/run_0489_native_league/selection.json');
    for (const model of challenger.models)
        if (model.sha256!==await hashFile(model.checkpoint)) throw Error('changed checkpoint');
    return challenger.models;
}

async function collect() {
    await fs.mkdir(root,{recursive:true});
    const lock=await acquireRunLock(root);
    try {
        const jobs=[];
        for (const [i,model] of (await models()).entries())
            for (let block=0;block<8;block++) jobs.push({model,seed:491000000+i*100000+block*1000,block});
        const hashes=await Promise.all([__filename,executable,teacher,'build-fresh/showdown_client.exe',require.resolve('./resident')].map(hashFile));
        await parallel(jobs,4,await resources(require('./trial.json')),Date.now()+3600000,async(job,lane)=>{
            const file=path.join(root,job.seed+'.json');
            // the original collector finished writing before its lock cleanup failed
            const original='49e2804fa5849e0728c82923839f27fe06984b12238ae83413c50d831b8236bd';
            const oldId=digest([job,[original,...hashes.slice(1)]]);
            const id=digest([job,hashes]);
            const saved=await verified(file).catch(e=>{if (e.code!=='ENOENT' && !e.message.startsWith('invalid record')) throw e;});
            if (saved?.id===oldId && saved.games.length===32) return;
            const state=await resume(file,id,{...job,games:[]});
            if (state.games.length===32) return;
            const agent=new Resident(job.model,1,'cpu',null,{executable,mixInference:true,audit:trace=>trace.map(row=>
                row.type==='event'?row.line:row.type==='request'?row.payload:row.command)});
            try {
                await agent.receive(-1,'ready');
                for (let i=state.games.length;i<32;i++) {
                    await lane.check();
                    const game=await agent.game(0,null,'native',job.seed,i,'tactical');
                    state.games.push({index:i,score:(game.result.reward+1)/2,trace:game.audit});
                    if (state.games.length%8===0) await publish(file,state);
                }
                console.log('collected',job.seed);
            } finally {await agent.close();}
        });
    } finally {await lock.release();}
}
if (require.main===module) collect().catch(e=>{console.error(e);process.exitCode=1;});
module.exports={models,root};
