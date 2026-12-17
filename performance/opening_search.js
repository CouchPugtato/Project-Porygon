'use strict';

const fs=require('node:fs/promises');
const path=require('node:path');
const sim=require('../external/pokemon-showdown/dist/sim');
const {AgentProcess,inferenceSeed,acquireRunLock}=require('../tools/counterfactual_rollout');
const {playGame,hashFile}=require('../tools/tactical_teacher_smoke');
const {digest,publish}=require('../tools/entity_trial');
const {resume}=require('../tools/entity_scale');
const {teacher,Resident}=require('./resident');
const {root}=require('./decisions');
const {accepted}=require('./demonstrations');
const {flatLabels,dir:fitDir}=require('./native_fit');
const {verified,format}=require('./native');
const {resources,parallel}=require('./scheduler');
const executable=path.resolve('build-local/league/resident.exe');
const dir=path.join(root,'run_0488_opening_search');

async function branch(model,index,proposal,repeat) {
    const seed=448800000;
    const worker=new Resident(model,1,'cpu',null,{executable});
    const lines=[];
    let first,request;
    try {
        await worker.receive(-1,'ready');
        const game=await playGame(sim,{format,seed,tactical_teacher:false,battle_timeout_seconds:60},index,{
            opponent:'tactical',agentFactory:(_,seeds,side)=>[0,1].map(i=>{
                if (i!==side) return new AgentProcess(teacher,seeds.inference[i],null,1,true);
                const agent=worker.player(0,inferenceSeed(seed,index,proposal)||1);
                return {...agent,send:msg=>{
                    lines.push(JSON.stringify(msg));
                    agent.send(msg);
                    if (msg.type==='request' && !request) request=digest(msg.payload);
                    if (msg.type==='decision_accepted' && !first) {
                        first=msg.command;
                        // every alternative gets the same continuation stream for this repeat
                        worker.send('continuation 0 '+(inferenceSeed(seed,index,repeat+20)||1));
                    }
                }};
            })
        });
        if (game.status!=='completed' || game.choice_rejections.length || !first || !request)
            throw Error(game.error??'rejected search branch');
        return {first,request,reward:game.result.reward,proposal,repeat,lines};
    } finally {await worker.close();}
}

function better(pairs) {
    if (pairs.length!==3) return false;
    let wins=0;
    for (const [i,[base,alt]] of pairs.entries()) {
        if (base.request!==alt.request || base.request!==pairs[0][0].request || base.first===alt.first ||
            base.first!==pairs[0][0].first || alt.first!==pairs[0][1].first || base.repeat!==i ||
            alt.repeat!==i || alt.reward<base.reward) return false;
        wins+=alt.reward>base.reward;
    }
    return wins>=2;
}

async function main() {
    const {candidate}=await verified(path.join(fitDir,'selection.json'));
    const limits=await resources(require('./trial.json'));
    const deadline=Date.now()+3600000;
    const hashes=await Promise.all([__filename,executable,teacher,'build-fresh/showdown_client.exe',
        require.resolve('./resident')].map(hashFile));
    const id=digest([candidate,hashes,format]);
    for (const m of candidate.models)
        if (await hashFile(m.checkpoint)!==m.sha256) throw Error('changed model');
    await fs.mkdir(dir,{recursive:true});
    const lock=await acquireRunLock(dir);
    let done=0;
    try {
        const rows=await parallel(Array.from({length:128},(_,i)=>i),4,limits,deadline,async(index,lane)=>{
            const file=path.join(dir,index+'.json');
            const state=await resume(file,digest([id,index]),{});
            if (state.complete) return state;
            const model=candidate.models[index%candidate.models.length];
            state.trials=[];
            const play=async (proposal,repeat)=>{
                await lane.check();
                const {lines,...trial}=await branch(model,index,proposal,repeat);
                state.trials.push(trial);
                return {...trial,lines};
            };
            const original=await play(0,0);
            if (original.reward<0) for (let j=1;j<=2;j++) {
                const alt=await play(j,0);
                if (alt.first===original.first || alt.reward<=0) continue;
                const pairs=[[original,alt]];
                for (let r=1;r<=2;r++) pairs.push([await play(0,r),await play(j,r)]);
                if (!better(pairs)) continue;
                state.text=flatLabels(accepted(alt.lines).text);
                break;
            }
            state.complete=true;
            await publish(file,state);
            if (++done%16===0) console.log('[search]',done+'/128');
            return state;
        });
        const selected=rows.filter(r=>r.text);
        const file=path.join(dir,'openings.jsonl');
        await fs.writeFile(file,selected.map(r=>r.text).join(''));
        const report={id,candidate,hashes,positions:rows.length,branches:rows.reduce((n,r)=>n+r.trials.length,0),
            losses:rows.filter(r=>r.trials[0].reward<0).length,focused:selected.length,file,sha256:await hashFile(file)};
        await publish(path.join(dir,'report.json'),report);
        console.log('accepted openings',selected.length,'of',report.losses,'losses');
    } finally {await lock.release();}
}

if(require.main===module) main().catch(e=>{console.error(e);process.exitCode=1;});
module.exports={better,dir,executable};
