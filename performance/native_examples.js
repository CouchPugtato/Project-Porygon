'use strict';

const fs = require('node:fs/promises');
const path = require('node:path');
const sim = require('../external/pokemon-showdown/dist/sim');
const {AgentProcess,acquireRunLock,inferenceSeed} = require('../tools/counterfactual_rollout');
const {playGame,hashFile} = require('../tools/tactical_teacher_smoke');
const {digest,publish} = require('../tools/entity_trial');
const {resume} = require('../tools/entity_scale');
const {accepted} = require('./demonstrations');
const {teacher,Resident} = require('./resident');
const {leaders,format} = require('./native');
const {root} = require('./decisions');
const {parallel,resources} = require('./scheduler');

const dir=path.join(root,'run_0486_native_examples');
const executable=path.resolve('build-local/imitation/resident.exe');

function opening(text) {
    const request=JSON.parse(text.split('\n').find(line=>line.startsWith('{"type":"request"')));
    const leads=request.payload.side.pokemon.filter(p=>p.active).map(p=>p.details.split(',')[0]);
    if (!leads.length) throw Error('missing leads');
    return leads.sort().join('|');
}

async function collect() {
    const limits=await resources(require('./trial.json'));
    const deadline=Date.now()+3600000;
    const models=(await leaders()).find(p=>p.name==='imitationPpo').models;
    const hashes=await Promise.all([__filename,teacher,executable,'build-fresh/showdown_client.exe',
        require.resolve('./demonstrations'),require.resolve('./resident')].map(hashFile));
    const id=digest({models,hashes,format});
    await fs.mkdir(dir,{recursive:true});
    const lock=await acquireRunLock(dir);
    const held=new Set();
    try {
        for (const [split,count] of [['validation',96],['train',512],['hard',192],['alternate',128]]) {
            let done=0;
            const rows=await parallel(Array.from({length:count},(_,i)=>i),4,limits,deadline,async(index,lane)=>{
                const file=path.join(dir,split+index+'.json');
                const row=await resume(file,digest([id,split,index]),{});
                if (row.text) return row;
                const hard=split==='hard' || split==='alternate';
                for (let retry=0;retry<4;retry++) {
                    await lane.check();
                    const seed=inferenceSeed(48601+retry*100000,index,['validation','train','hard','alternate'].indexOf(split)) || 1;
                    const lines=[];
                    const alternate=split==='alternate';
                    const worker=alternate ? new Resident(models[index%3],1,'cpu',null,{executable,temperature:0.5}) : null;
                    try {
                        if (worker) await worker.receive(-1,'ready');
                        const game=await playGame(sim,{format,seed,tactical_teacher:!alternate,agent_omp_threads:1,
                            battle_timeout_seconds:60},index,{opponent:hard?'tactical':'random',
                            agentFactory:(_,seeds,side)=>[0,1].map(i=>{
                                if (i!==side) return hard ? new AgentProcess(teacher,seeds.inference[i],null,1,true) : null;
                                if (!worker) return new AgentProcess(teacher,seeds.inference[i],null,1,true,line=>lines.push(line));
                                const agent=worker.player(0,seeds.inference[i]);
                                return {...agent,send:m=>{lines.push(JSON.stringify(m));agent.send(m);}};
                            })});
                        if (game.status!=='completed' || game.choice_rejections.length || game.coverage?.tactical_fallbacks) {
                            (row.rejected??=[]).push({seed,error:game.error??game.choice_rejections});
                            await publish(file,row);
                            continue;
                        }
                        const sample=accepted(lines);
                        const leads=opening(sample.text);
                        if (held.has(leads)) continue;
                        Object.assign(row,sample,{seed,leads,result:game.result.result});
                        await publish(file,row);
                        if (++done%32===0) console.log(split,done+'/'+count);
                        return row;
                    } finally {await worker?.close();}
                }
                throw Error('failed to collect '+file);
            });
            if (split==='validation') for (const row of rows) held.add(row.leads);
            const selected=rows.filter(r=>split!=='alternate'||r.result==='win');
            const output=path.join(dir,split+'.jsonl');
            await fs.writeFile(output,selected.map(r=>r.text).join(''));
            await publish(path.join(dir,split+'.json'),{id,split,hashes,format,count:selected.length,
                decisions:selected.reduce((n,r)=>n+r.decisions,0),sha256:await hashFile(output),
                rejected:rows.reduce((n,r)=>n+(r.rejected?.length??0),0)});
        }
    } finally {await lock.release();}
}

if(require.main===module) collect().catch(e=>{console.error(e);process.exitCode=1;});
module.exports={dir,opening};

