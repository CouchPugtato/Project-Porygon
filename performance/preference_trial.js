'use strict';

const fs=require('node:fs/promises');
const {root,seedFor,split}=require('./strategy_data');
const {positions}=require('./strategy_samples');
const {verified}=require('./native');
const {parallel,resources}=require('./scheduler');
const {digest,publish}=require('../tools/entity_trial');
const {hashFile}=require('../tools/tactical_teacher_smoke');
const {acquireRunLock}=require('../tools/counterfactual_rollout');
const {dir,file,assess,plan}=require('./preference_data');
const {actionInput}=require('./preference_features');
const {variants,train,select,evaluate,generalizes}=require('./preference_model');

const target='models/diagnostics/run_0549_preference_model';

function encode(game,row) {
    const step=positions(game).find(r=>digest(r.view)===row.key);
    if (!step || digest(step.x)!==digest(row.x)) throw Error('mismatched action observation');
    const team=digest(game.trace.find(e=>e.active).side.pokemon.map(p=>p.details).sort());
    if (team!==row.team || row.commands.length!==2 || row.commands[0]===row.commands[1])
        throw Error('inconsistent candidate pair');
    const actions=row.commands.map((cmd,i)=>actionInput(step.view,cmd,row.features[i]));
    return {actions,embedding:row.embedding,label:assess(row.groups)};
}

async function load(check) {
    const scale=await verified(dir+'/scale.json'),gate=await verified(dir+'/gate.json');
    if (scale.id!==gate.id || !gate.passed || digest(scale.plan)!==digest(plan))
        throw Error('missing matching preference collection');
    const manifest=await verified(root+'/manifest.json');
    const teams=new Set(),keys=new Set(),hashes=[];
    const data={fit:[],selection:[],test:[]};
    for (let i=3*plan.firstBlock;i<3*plan.end;i++) {
        await check();
        const state=await verified(file(i)),block=Math.floor(i/3);
        const meta=manifest.sources.find(s=>s.seed===state.seed);
        const battleFile=root+'/'+state.seed+'.json';
        if (state.id!==digest([scale.id,i]) || state.seed!==seedFor(i%3,block) || state.split!==split(block) ||
            state.split!==meta?.split || await hashFile(battleFile)!==meta.hash) throw Error('incorrect data split');
        hashes.push(digest(state));
        const battles=await verified(battleFile);
        const games=new Map(battles.games.map(g=>[g.index,g]));
        for (const row of state.rows) {
            if (!games.has(row.index) || keys.has(row.key) || teams.has(row.team)) throw Error('duplicate preference');
            keys.add(row.key);
            teams.add(row.team);
            data[state.split].push(encode(games.get(row.index),row));
        }
    }
    if (teams.size!==scale.rows) throw Error('incomplete preference data');
    return {data,hashes};
}

async function run() {
    await fs.mkdir(target,{recursive:true});
    const lock=await acquireRunLock(target);
    try {
        await parallel([0],1,await resources(require('./trial.json')),Date.now()+7200000,async(_,lane)=>{
            const {data,hashes}=await load(lane.check);
            const sources=await Promise.all([__filename,require.resolve('./preference_model'),
                require.resolve('./preference_features'),require.resolve('./correction_model')].map(hashFile));
            const id=digest([hashes,sources]);
            const models=[];
            for (const kind of variants) {
                await lane.check();
                models.push(train(data.fit,kind));
            }
            const {model,selection}=select(models,data.selection);
            // freeze the choice before evaluating any test labels
            await publish(target+'/selection.json',{id,model,selection});
            const test=evaluate(model,data.test);
            const report={id,kind:model.kind,high:model.easy,trained:model.size,selection,test,passed:generalizes(test)};
            await publish(target+'/report.json',report);
            console.log(JSON.stringify(report,null,2));
        });
    } finally {await lock.release();}
}
if (require.main===module) run().catch(e=>{console.error(e.stack.slice(0,950));process.exitCode=1;});
module.exports={encode,target};

