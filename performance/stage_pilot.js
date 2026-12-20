'use strict';

const fs=require('node:fs/promises');
const {prior}=require('./rollout_world');
const {Rollouts,InvalidBranch}=require('./rollout_pair');
const {generate,hypotheses,replay}=require('./stage_world');
const {models}=require('./search_data');
const {settings}=require('./forecast_player');
const {parallel,resources}=require('./scheduler');
const {resume}=require('../tools/entity_scale');
const {digest,publish}=require('../tools/entity_trial');
const {hashFile}=require('../tools/tactical_teacher_smoke');
const {acquireRunLock,inferenceSeed}=require('../tools/counterfactual_rollout');

const dir='models/diagnostics/run_0522_stage_rollouts';
const plan={seed:52251,counts:{opening:16,midgame:48,endgame:64},attempts:24,
    looks:[8,16,32,48],holdout:16,minimumDecisive:64,minimumRate:0.70,lower:0.5,
    parentGain:0.05,teacherGain:0,minimumRank:0.65};
const file=i=>dir+'/sample_'+i+'.json';
const phases=Object.entries(plan.counts).flatMap(([name,count])=>Array(count).fill(name));
const gap=r=>r.scores[1]-r.scores[0];

function stop(panel,index) {
    const n=panel.length;
    if (index===1) return n===plan.holdout;
    if (!plan.looks.includes(n)) return false;
    if (n===plan.looks.at(-1)) return true;
    const values=panel.map(gap);
    const total=values.reduce((a,b)=>a+b,0);
    const squares=values.reduce((a,b)=>a+b*b,0);
    // search budget heuristic with a separate fixed evaluation panel
    if (squares===0 && n>=16) return true;
    return Math.abs(total)>=2.1*Math.sqrt(squares+1);
}

function select(candidates,phase) {
    return candidates.filter(c=>c.phase===phase).sort((a,b)=>
        b.flags.length-a.flags.length || a.key.localeCompare(b.key))[0];
}

async function job(index,id,pool,model,data,lane) {
    const path=file(index),phase=phases[index];
    const state=await resume(path,digest([id,index]),{index,phase,attempt:0,skips:{},complete:false});
    if (state.complete) return state;
    const runner=new Rollouts(model,data);
    const skip=reason=>{
        state.skips[reason]=(state.skips[reason]??0)+1;
        state.attempt++;
        delete state.sample;
    };
    try {
        while (state.attempt<plan.attempts) {
            await lane.check();
            const seed=inferenceSeed(plan.seed,index*plan.attempts+state.attempt,0);
            const side=index%2?'p2':'p1';
            let game;
            try {game=await generate(pool,runner,seed,side);}
            catch (e) {
                if (!(e instanceof InvalidBranch)) throw e;
                skip(e.message);
                continue;
            }
            const row=select(game.candidates,phase);
            if (!row) {
                skip('no disagreement');
                continue;
            }
            if (!replay(row,game.teams)) {
                skip('source replay');
                continue;
            }
            const sample=state.sample??={key:row.key,seed,side,commands:row.commands,turn:row.view.turn,
                flags:row.flags,x:row.x,panels:[[],[]],attempts:[0,0],rejected:{},retries:{}};
            if (sample.key!==row.key || digest(sample.commands)!==digest(row.commands))
                throw Error('changed source on resume');
            runner.retries=sample.retries;
            const cache=new Map();
            const reject=key=>sample.rejected[key]=(sample.rejected[key]??0)+1;
            for (const [p,panel] of sample.panels.entries()) {
                const base=inferenceSeed(seed,p,9);
                while (!stop(panel,p) && sample.attempts[p]<600) {
                    await lane.check();
                    const t=sample.attempts[p]++;
                    const teams=hypotheses(row,game.teams,pool,inferenceSeed(base,t,1));
                    const roster=digest(teams);
                    if (!cache.has(roster)) cache.set(roster,replay(row,teams));
                    const position=cache.get(roster);
                    if (!position) {
                        reject('history mismatch');
                        continue;
                    }
                    try {
                        const result=await runner.matched({position,roster},row,inferenceSeed(base,t,2),
                            Boolean((panel.length+p)%2),!panel.length);
                        panel.push(result);
                        if (panel.length%4===0) await publish(path,state);
                    } catch (e) {
                        if (!(e instanceof InvalidBranch)) throw e;
                        reject(e.message);
                        if (e.message==='outside legal shortlist') break;
                    }
                }
                if (!stop(panel,p)) break;
            }
            if (!sample.panels.every(stop)) {
                skip('insufficient matched worlds');
                runner.retries={};
                continue;
            }
            state.complete=true;
            await publish(path,state);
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
        const hashes=await Promise.all([__filename,...['./stage_world','./rollout_world','./rollout_pair',
            './correction_features','../tools/position_simulator','../external/pokemon-showdown/dist/sim/battle']
            .map(f=>require.resolve(f))].map(hashFile));
        const id=digest([plan,hashes,pool.hash,data.id,parents]);
        const manifest=await resume(dir+'/plan.json',id,{plan,hashes,prior:pool.hash,settings:data.id,parents});
        await publish(dir+'/plan.json',manifest);
        const limits=await resources({...require('./trial.json'),gpus:[]});
        let n=0;
        const results=await parallel(phases.map((_,i)=>i),2,limits,start+7200000,async(i,lane)=>{
            const result=await job(i,id,pool,parents[i%parents.length],data,lane);
            const elapsed=(Date.now()-start)/1000;
            console.log(++n+'/'+phases.length,phases[i],Math.round(elapsed)+'s','eta',Math.round(elapsed*(phases.length-n)/n)+'s');
            return result;
        });
        await publish(dir+'/complete.json',{id,checksum:digest(results)});
    } finally {await lock.release();}
}
if (require.main===module) run().catch(e=>{console.error(String(e.stack).slice(0,1400));process.exitCode=1;});
module.exports={dir,file,phases,plan,gap,stop,select};

