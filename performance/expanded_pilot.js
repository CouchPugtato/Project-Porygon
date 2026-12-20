'use strict';

const fs=require('node:fs/promises');
const {source}=require('./expanded_actions');
const {prior}=require('./rollout_world');
const {Rollouts,InvalidBranch}=require('./rollout_pair');
const {hypotheses,replay}=require('./stage_world');
const {phases,stop}=require('./stage_pilot');
const {models}=require('./search_data');
const {verified}=require('./native');
const {settings}=require('./forecast_player');
const {parallel,resources}=require('./scheduler');
const {resume}=require('../tools/entity_scale');
const {digest,publish}=require('../tools/entity_trial');
const {hashFile}=require('../tools/tactical_teacher_smoke');
const {acquireRunLock,inferenceSeed}=require('../tools/counterfactual_rollout');

const dir='models/diagnostics/run_0523_expanded_search';
const plan={seed:52301,phases,attempts:48,worldLimit:800,holdout:16,looks:[8,16,32],
    decisive:64,agreement:0.70,lower:0.5,ceiling:0.10,parent:0.05,teacher:0.03,ranking:0.65};
const file=i=>dir+'/sample_'+i+'.json';

function order(panel,indices) {
    const total=i=>panel.reduce((s,r)=>s+r.scores[i],0);
    return indices.slice().sort((i,j)=>total(j)-total(i)||i-j);
}

function race(panel,width) {
    const all=Array.from({length:width},(_,i)=>i);
    let alternatives=all.slice(2);
    for (const [i,n] of plan.looks.entries()) {
        if (panel.length<n) return {next:[0,1,...alternatives]};
        const rows=panel.slice(0,n);
        alternatives=order(rows,alternatives);
        if (i===plan.looks.length-1) {
            const expanded=order(rows,[0,1,...alternatives]);
            const count=panel.findIndex((_,j)=>stop(panel.slice(0,j+1),0))+1;
            return {next:count?[]:[0,1],expanded,baseline:count?order(panel.slice(0,count),[0,1])[0]:null,count};
        }
        alternatives=alternatives.slice(0,2-i);
    }
}

function next(sample,p) {
    if (!p) return race(sample.panels[0],sample.commands.length).next;
    return sample.panels[1].length===plan.holdout?[]:sample.commands.map((_,i)=>i);
}

async function collect(sample,row,teams,pool,runner,lane,save) {
    const cache=new Map();
    const reject=key=>sample.rejected[key]=(sample.rejected[key]??0)+1;
    runner.retries=sample.retries;
    for (const [p,panel] of sample.panels.entries()) {
        const base=inferenceSeed(row.seed,p,9);
        while (true) {
            const indices=next(sample,p);
            if (!indices.length) break;
            if (sample.attempts[p]>=plan.worldLimit) return false;
            await lane.check();
            const t=sample.attempts[p]++;
            const proposal=hypotheses(row,teams,pool,inferenceSeed(base,t,1));
            const roster=digest(proposal);
            if (!cache.has(roster)) cache.set(roster,replay(row,proposal));
            const position=cache.get(roster);
            if (!position) {
                reject('history mismatch');
                continue;
            }
            const commands=indices.map(i=>row.commands[i]);
            try {
                // shared parent and teacher results for the two searches
                const result=await runner.matched({position,roster},{view:row.view,commands},
                    inferenceSeed(base,t,2),Boolean((panel.length+p)%2),!panel.length);
                const scores=row.commands.map(()=>null);
                indices.forEach((i,j)=>scores[i]=result.scores[j]);
                panel.push({...result,scores});
                if (panel.length%8===0) await save();
            } catch (e) {
                if (!(e instanceof InvalidBranch)) throw e;
                reject(e.message);
                if (e.message==='outside legal shortlist' || e.message.startsWith('root ')) return false;
            }
        }
    }
    return true;
}

async function job(index,id,pool,parent,data,model,lane) {
    const path=file(index),phase=phases[index];
    const state=await resume(path,digest([id,index]),{index,phase,attempt:0,skips:{},complete:false});
    if (state.complete) return state;
    const runner=new Rollouts(parent,data);
    const save=()=>publish(path,state);
    const skip=async reason=>{
        state.skips[reason]=(state.skips[reason]??0)+1;
        state.attempt++;
        delete state.sample;
        runner.retries={};
        await save();
    };
    try {
        while (state.attempt<plan.attempts) {
            await lane.check();
            const seed=inferenceSeed(plan.seed,index*plan.attempts+state.attempt,0);
            const side=index%2?'p2':'p1';
            let game;
            try {game=await source(pool,runner,seed,side,phase,model);}
            catch (e) {
                if (!(e instanceof InvalidBranch)) throw e;
                await skip(e.message);
                continue;
            }
            if (!game) {
                await skip('no eligible disagreement');
                continue;
            }
            const {row,teams}=game;
            if (!replay(row,teams)) {
                await skip('source replay');
                continue;
            }
            const {key,commands,x,flags,legal,screened,residual,kinds,scores}=row;
            const sample=state.sample??={key,seed,side,turn:row.view.turn,commands,x,flags,legal,screened,
                residual,kinds,scores,panels:[[],[]],attempts:[0,0],rejected:{},retries:{}};
            if (sample.key!==key || digest(sample.commands)!==digest(commands)) throw Error('changed source');
            if (!await collect(sample,row,teams,pool,runner,lane,save)) {
                await skip(Object.keys(sample.rejected).at(-1)??'budget');
                continue;
            }
            state.complete=true;
            await save();
            return state;
        }
        throw Error('position budget exhausted '+index+' '+JSON.stringify(state.skips));
    } finally {await runner.close();}
}

async function run() {
    await fs.mkdir(dir,{recursive:true});
    const lock=await acquireRunLock(dir);
    const start=Date.now();
    try {
        const pool=await prior(),parents=await models(),data=await settings();
        const {model}=await verified('models/diagnostics/run_0511_corrections/model2.json');
        const hashes=await Promise.all([__filename,...['./expanded_actions','./stage_pilot','./stage_world','./rollout_world',
            './rollout_pair','./correction_features','./correction_model','../tools/opening_actions',
            '../tools/position_simulator','../external/pokemon-showdown/dist/sim/battle']
            .map(f=>require.resolve(f))].map(hashFile));
        const id=digest([plan,hashes,pool.hash,data.id,parents,model]);
        const manifest=await resume(dir+'/plan.json',id,{plan,hashes,prior:pool.hash,settings:data.id,parents});
        await publish(dir+'/plan.json',manifest);
        const limits=await resources({...require('./trial.json'),gpus:[]});
        let n=0;
        const results=await parallel(phases.map((_,i)=>i),2,limits,start+7200000,async(i,lane)=>{
            const result=await job(i,id,pool,parents[i%parents.length],data,model,lane);
            const elapsed=(Date.now()-start)/1000;
            console.log(++n+'/'+phases.length,phases[i],Math.round(elapsed)+'s','eta',Math.round(elapsed*(phases.length-n)/n)+'s');
            return result;
        });
        await publish(dir+'/complete.json',{id,checksum:digest(results)});
    } finally {await lock.release();}
}
if (require.main===module) run().catch(e=>{console.error(String(e.stack).slice(0,1600));process.exitCode=1;});
module.exports={dir,file,plan,order,race,next,collect};

