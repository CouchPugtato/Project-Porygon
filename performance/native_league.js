'use strict';

const fs=require('node:fs/promises');
const path=require('node:path');
const {acquireRunLock}=require('../tools/counterfactual_rollout');
const {hashFile}=require('../tools/tactical_teacher_smoke');
const {digest,publish}=require('../tools/entity_trial');
const {root}=require('./decisions');
const {verified,evaluate,leaders}=require('./native');
const {select,dataset,dir:fitDir}=require('./native_fit');
const {dir:examples}=require('./native_examples');
const {dir:searchDir}=require('./opening_search');
const {parallel,resources,profile}=require('./scheduler');
const {train,validate}=require('./run');
const {schedule}=require('./campaign');

const dir=path.join(root,'run_0489_native_league');
const executable=path.resolve('build-local/native-rl/resident.exe');

async function main() {
    const config={...require('./trial.json'),run:path.basename(dir),decisions:5000,trainingSeed:248900000,
        evaluationSeed:348900000,gamesPerOpponent:64,seedWorkers:3,batch:2,snapshotBatches:16,
        tacticalPercent:40,seconds:7200};
    validate(config);
    const limits=await resources(config);
    const deadline=Date.now()+config.seconds*1000;
    const search=await verified(path.join(searchDir,'report.json'));
    const hard=await dataset(examples,'hard');
    const {candidate}=await verified(path.join(fitDir,'selection.json'));
    const [,,champion]=await leaders();
    delete champion.reference;
    if (digest(search.candidate)!==digest(candidate) || search.sha256!==await hashFile(search.file))
        throw Error('search candidate changed');
    const history=[...candidate.models,...champion.models];
    const mix={tactical:40,historical:50};
    const hashes=await Promise.all([__filename,executable,'build-fresh/showdown_client.exe',
        ...['./resident','./campaign','./run','./native'].map(f=>require.resolve(f))].map(hashFile));
    await fs.mkdir(dir,{recursive:true});
    const lock=await acquireRunLock(dir);
    try {
        const coaching=path.join(dir,'coaching.jsonl');
        await fs.writeFile(coaching,Buffer.concat(await Promise.all([search.file,hard.file].map(f=>fs.readFile(f)))));
        const coach={file:coaching,sha256:await hashFile(coaching),focused:search.focused,
            start:candidate.models[0].decisions,budget:config.decisions};
        const profiles=[champion];
        if (candidate.name!==champion.name) profiles.push(candidate);
        for (const name of ['league','mixed']) {
            const file=f=>path.join(dir,name,f);
            await fs.mkdir(file(''),{recursive:true});
            const options={executable,mixInference:true,coach:name==='mixed'?coach:null};
            const id=digest({hashes,config,options,history,candidate,mix});
            const plan={config,teams:null,file,options,id,schedule:schedule(mix,history,config.trainingSeed)};
            const start=performance.now();
            const states=await parallel(candidate.models,config.seedWorkers,limits,deadline,
                (m,lane)=>train(plan,m,lane));
            const rows=states.flatMap(s=>s.rows);
            const models=states.map(s=>({...s.model,profile:name}));
            const peak=Math.max(...rows.map(r=>r.kl));
            if (peak>0.05 || states.some((s,i)=>s.model.decisions!==candidate.models[i].decisions+config.decisions))
                throw Error('failed update checks');
            if (options.coach && states.some(s=>!(s.rows[0].imitationWeight>s.rows.at(-1).imitationWeight)))
                throw Error('missing imitation decay');
            const elapsed=(performance.now()-start)/1000;
            const timing=profile(rows,elapsed);
            const games=rows.flatMap(r=>r.outcomes);
            const counts=Object.fromEntries(['random','tactical','historical'].map(o=>[o,games.filter(g=>g[0]===o).length]));
            await publish(file('training.json'),{id,hashes,config,mix,history,options,candidate,models,counts,peak,timing});
            profiles.push({name,temperature:1,models});
        }
        const results=await evaluate(path.join(dir,'screen'),executable,profiles,
            config.evaluationSeed,config.gamesPerOpponent,deadline);
        const selected=select(results,profiles);
        // retain a challenger for confirmation even if the champion wins the screen
        const challenger=selected===champion?profiles.slice(1).sort((a,b)=>
            results[b.name+'/tactical'].score-results[a.name+'/tactical'].score)[0]:selected;
        await publish(path.join(dir,'selection.json'),{profiles,results,selected,challenger});
        console.log('screen winner',selected.name,'challenger',challenger.name);
    } finally { await lock.release(); }
}
if (require.main===module) main().catch(e=>{console.error(e);process.exitCode=1;});
module.exports={dir,executable};

