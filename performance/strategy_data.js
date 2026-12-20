'use strict';

const fs=require('node:fs/promises');
const {models}=require('./search_data');
const {verified}=require('./native');
const {parallel,resources}=require('./scheduler');
const {digest,publish}=require('../tools/entity_trial');
const {hashFile}=require('../tools/tactical_teacher_smoke');
const {acquireRunLock}=require('../tools/counterfactual_rollout');
const {resume}=require('../tools/entity_scale');
const live=require('./live_search');
const {settings,start}=require('./forecast_player');

const root='models/diagnostics/run_0537_strategy_data';
const blocks=28;
const games=60;
const opponents=[['screen','screen'],['screen','defense'],['defense','screen'],
    ['defense','defense'],['raw','raw'],['screen','screen']];
const split=block=>block<20?'fit':block<24?'selection':'test';
const seedFor=(lane,block)=>537000000+lane*100000+block*1000;

function visible(trace) {
    return trace.map(row=>row.type==='event'?(row.line.startsWith('|t:|')?'|t:|':row.line):
        row.type==='request'?row.payload:row.command);
}

async function collect() {
    await fs.mkdir(root,{recursive:true});
    const lock=await acquireRunLock(root);
    try {
        const parents=await models(),data=await settings();
        const {model}=await verified('models/diagnostics/run_0511_corrections/model2.json');
        const hashes=await Promise.all([__filename,live.executable,...['./live_search','./expanded_actions',
            '../external/pokemon-showdown/dist/sim/battle'].map(f=>require.resolve(f))].map(hashFile));
        const identity=digest([parents,data.id,model,hashes]);
        const jobs=Array.from({length:blocks},(_,b)=>parents.map((_,i)=>({i,b,seed:seedFor(i,b)}))).flat();
        const started=Date.now();
        let count=0;
        const sources=await parallel(jobs,2,await resources(require('./trial.json')),started+7200000,async(job,lane)=>{
            const {i,b,seed}=job;
            const file=root+'/'+seed+'.json';
            const state=await resume(file,digest([identity,job]),{seed,split:split(b),games:[]});
            const agents=new Map();
            async function player(kind,side) {
                const key=kind+side;
                if (!agents.has(key)) {
                    const agent=kind==='screen'?await live.start(parents[i],data,null,model,
                        {width:1,rollouts:0,decisionMs:6500,rebuildMs:225,gameMs:27000}):await start(parents[i],kind,data);
                    if (!side) agent.audit=visible;
                    agents.set(key,agent);
                }
                return agents.get(key);
            }
            try {
                for (let n=state.games.length;n<games;n++) {
                    await lane.check();
                    const [us,them]=opponents[(n+b+i)%opponents.length];
                    const agent=await player(us,0),other=await player(them,1);
                    // every battle gets an independent team draw and alternating seat
                    const index=2*n+(n+b+i)%2;
                    const game=await agent.game(0,null,'native',seed,index,'historical',other);
                    state.games.push({index,us,them,score:(game.result.reward+1)/2,trace:game.audit});
                    if (state.games.length%15===0) await publish(file,state);
                }
                count++;
                const seconds=(Date.now()-started)/1000;
                console.log('strategy',count*games,'of',jobs.length*games,Math.round(seconds)+'s','eta',Math.round(seconds*(jobs.length-count)/count)+'s');
                return {seed,split:split(b),hash:await hashFile(file)};
            } finally {await Promise.all([...agents.values()].map(a=>a.close()));}
        });
        await publish(root+'/manifest.json',{identity,sources,games:games*jobs.length});
    } finally {await lock.release();}
}
if (require.main===module) collect().catch(e=>{console.error(e.stack.slice(0,900));process.exitCode=1;});
module.exports={root,split,seedFor,blocks,games};

