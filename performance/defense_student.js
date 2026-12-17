'use strict';

const fs=require('node:fs/promises');
const path=require('node:path');
const {Defender,eligible}=require('./defense_match');
const {models}=require('./search_data');
const {file}=require('./response_fit');
const {file:valueFile}=require('./search_value');
const {verified,evaluate}=require('./native');
const {dataset,fit,flatLabels}=require('./native_fit');
const {opening}=require('./native_examples');
const {accepted}=require('./demonstrations');
const {parallel,resources}=require('./scheduler');
const {hashFile}=require('../tools/tactical_teacher_smoke');
const {acquireRunLock}=require('../tools/counterfactual_rollout');
const {resume}=require('../tools/entity_scale');
const {digest,publish}=require('../tools/entity_trial');

const executable='build-local/defense/resident.exe';
const dir='models/diagnostics/run_0500_defense_student';

class Recorder extends Defender {
    player(...args) {
        const agent=super.player(...args);
        this.lines=[];
        return {...agent,send:msg=>{
            this.lines.push(JSON.stringify(msg));
            agent.send(msg);
        }};
    }
}

async function authorize() {
    const record=await verified('models/diagnostics/run_0499_defense/report.json');
    const {stage,report,selected,hashes,trainingEligible}=record;
    if (stage!=='confirm'||!trainingEligible||!eligible({tactical:report.tactical[selected],
        random:report.random[selected]},report.direct)) throw Error('search confirmation required');
    for (const name of [executable,file,valueFile,require.resolve('./defense_match'),require.resolve('./defense'),
        require.resolve('./response_fit'),require.resolve('./position'),require.resolve('./resident')])
        if (!hashes.includes(await hashFile(name))) throw Error('changed search teacher '+name);
    return record;
}

async function collect(record,parents,limits,deadline) {
    const data={...await verified(file),weights:(await verified(valueFile)).weights};
    const held=new Set();
    const id=digest([parents,record,await hashFile(__filename)]);
    for (const [split,count] of [['validation',16],['train',64]]) {
        const shards=await parallel(parents,3,limits,deadline,async(model,lane)=>{
            const seed=500000000+lane.index*100000+(split==='train'?10000:0);
            const name=path.join(dir,split+lane.index+'.json');
            const state=await resume(name,digest([id,seed,count]),{games:[],next:0});
            if (state.games.length===count) return state.games;
            const agent=new Recorder(model,1,'cpu',null,{executable,mixInference:true});
            try {
                await agent.receive(-1,'ready');
                agent.data=data;
                agent.mode=record.selected;
                agent.send('defense');
                while (state.games.length<count) {
                    await lane.check();
                    if (state.next>=count*2) throw Error('too many rejected demonstrations');
                    // one seat per team pair across training and validation
                    const index=2*state.next+state.next%2;
                    const game=await agent.game(0,null,'native',seed,index,'tactical');
                    state.next++;
                    if (game.choice_rejections.length) continue;
                    const sample=accepted(agent.lines);
                    const leads=opening(sample.text);
                    if (held.has(leads)) continue;
                    state.games.push({...sample,leads,seed,index,outcome:game.result.result});
                    if (state.games.length%8===0) await publish(name,state);
                }
                return state.games;
            } finally {await agent.close();}
        });
        const games=shards.flat();
        if (split==='validation') for (const g of games) held.add(g.leads);
        else if (games.some(g=>held.has(g.leads))) throw Error('overlapping leads');
        const output=path.join(dir,split+'.jsonl');
        await fs.writeFile(output,games.map(g=>flatLabels(g.text)).join(''));
        await publish(path.join(dir,split+'.json'),{split,id,count:games.length,
            decisions:games.reduce((n,g)=>n+g.decisions,0),sha256:await hashFile(output)});
    }
}

async function main() {
    const record=await authorize();
    const parents=await models();
    const limits=await resources(require('./trial.json'));
    const deadline=Date.now()+7200000;
    await fs.mkdir(dir,{recursive:true});
    const lock=await acquireRunLock(dir);
    try {
        await collect(record,parents,limits,deadline);
        const train=await dataset(dir,'train'),validation=await dataset(dir,'validation');
        const fits=await parallel(parents,2,limits,deadline,async parent=>
            fit(parent,path.join(dir,'fit'),train,validation,'tune',deadline));
        const profiles=[{name:'parent',models:parents},{name:'student',models:fits.map(f=>f.model)}];
        const results=await evaluate(path.join(dir,'evaluation'),executable,profiles,501000000,64,deadline);
        await publish(path.join(dir,'report.json'),{teacher:record.selected,profiles,train,validation,results});
    } finally {await lock.release();}
}
if (require.main===module) main().catch(e=>{console.error(e);process.exitCode=1;});
module.exports={authorize};

