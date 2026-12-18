'use strict';

const fs=require('node:fs/promises');
const {prior,positions,sample}=require('./rollout_world');
const {Rollouts,InvalidBranch}=require('./rollout_pair');
const {models}=require('./search_data');
const {settings}=require('./forecast_player');
const {parallel,resources}=require('./scheduler');
const {resume}=require('../tools/entity_scale');
const {digest,publish}=require('../tools/entity_trial');
const {hashFile}=require('../tools/tactical_teacher_smoke');
const {acquireRunLock,inferenceSeed}=require('../tools/counterfactual_rollout');

const dir='models/diagnostics/run_0521_opening_rollouts';
const plan={seed:52101,positions:64,worlds:12,attempts:48,minimumDecisive:32,minimumAgreementLower:0.5};
const file=i=>dir+'/position_'+i+'.json';

async function collect(row,index,id,pool,runner,lane) {
    const path=file(index);
    const state=await resume(path,id,{key:row.key,commands:row.commands,reference:row.reference,
        side:row.view.side,panels:[[],[]],attempts:[0,0],rejected:{},complete:false});
    if (state.complete) return state;
    const seen=new Set(state.panels.flat().map(r=>r.roster));
    for (const [panel,results] of state.panels.entries()) {
        const base=inferenceSeed(plan.seed,index,panel);
        while (results.length<plan.worlds && state.attempts[panel]<plan.attempts) {
            await lane.check();
            const attempt=state.attempts[panel]++;
            const reject=reason=>state.rejected[reason]=(state.rejected[reason]??0)+1;
            const world=sample(row.view,pool,inferenceSeed(base,attempt,0));
            if (!world.position) {
                reject(world.reason);
                if (world.reason==='own_request_not_reconstructable') break;
                continue;
            }
            if (seen.has(world.roster)) {
                reject('duplicate roster');
                continue;
            }
            try {
                const seed=inferenceSeed(base,attempt,1);
                const result=await runner.matched(world,row,seed,Boolean((panel+results.length)%2),!results.length);
                results.push(result);
                seen.add(world.roster);
                if (results.length%4===0) await publish(path,state);
            } catch (e) {
                if (!(e instanceof InvalidBranch)) throw e;
                reject(e.message);
            }
        }
        if (results.length!==plan.worlds) break;
    }
    state.complete=true;
    state.usable=state.panels.every(p=>p.length===plan.worlds);
    await publish(path,state);
    return state;
}

async function run() {
    const start=Date.now();
    await fs.mkdir(dir,{recursive:true});
    const lock=await acquireRunLock(dir);
    try {
        const pool=await prior(),source=await positions(pool),parents=await models(),data=await settings();
        const rows=source.rows.filter(row=>row.block>2 && row.commands[0]!==row.commands[1]);
        const hashes=await Promise.all([__filename,...['./rollout_world','./rollout_pair','../tools/opening_world',
            '../tools/position_simulator','../tools/belief_state','../external/pokemon-showdown/dist/sim/battle']
            .map(f=>require.resolve(f))].map(hashFile));
        const id=digest([plan,hashes,pool.hash,data.id,parents,rows]);
        const manifest=await resume(dir+'/plan.json',id,{plan,counts:source.counts,eligible:rows.length,
            prior:pool.hash,settings:data.id,hashes,parents,keys:rows.map(r=>r.key)});
        await publish(dir+'/plan.json',manifest);
        const limits=await resources({...require('./trial.json'),gpus:[]});
        let n=0,i=0;
        while (n<plan.positions) {
            if (i>=rows.length) throw Error('insufficient supported positions');
            const jobs=rows.slice(i,i+Math.min(2,plan.positions-n));
            const results=await parallel(jobs,2,limits,start+7200000,async(row,lane)=>{
                const runner=new Rollouts(parents[row.lane],data);
                try {return await collect(row,i+lane.index,digest([id,row.key]),pool,runner,lane);}
                finally {await runner.close();}
            });
            i+=results.length;
            n+=results.filter(s=>s.usable).length;
            console.log('openings',n,'of',plan.positions,'examined',i,'elapsed',Math.round((Date.now()-start)/1000)+'s');
        }
        await publish(dir+'/complete.json',{id,examined:i,usable:n});
    } finally {await lock.release();}
}
if (require.main===module) run().catch(e=>{console.error(String(e.stack).slice(0,1600));process.exitCode=1;});
module.exports={dir,file,collect,plan};

