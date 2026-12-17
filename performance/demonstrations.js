'use strict';

const path = require('node:path');
const fs = require('node:fs/promises');
const sim = require('../external/pokemon-showdown/dist/sim');
const {acquireRunLock,mix32} = require('../tools/counterfactual_rollout');
const {hashFile,playGame} = require('../tools/tactical_teacher_smoke');
const {task,digest,publish} = require('../tools/entity_trial');
const {resume} = require('../tools/entity_scale');
const {teacher} = require('./resident');
const {frozen,root} = require('./decisions');
const {order} = require('./action_trial');
const {pair} = require('./campaign');
const {parallel,resources} = require('./scheduler');

const dir = path.join(root,'run_0482_demonstrations');

function accepted(lines) {
    const events = [];
    for (const line of lines) {
        const msg = JSON.parse(line);
        events.push(msg);
        if (msg.type === 'battle_end') break;
    }
    const decisions = events.filter(m=>m.type === 'decision_accepted').length;
    if (!decisions || decisions !== events.filter(m=>m.type === 'request').length ||
        events.at(-1)?.type !== 'battle_end' || events.some(m=>m.battle_id !== events[0].battle_id))
        throw Error('incomplete demonstration');
    return {decisions,text:events.map(m=>JSON.stringify(m)+'\n').join('')};
}

async function collect() {
    const {plan} = await frozen();
    const config = {format:task.format,checkpoint:teacher,agent_omp_threads:1,battle_timeout_seconds:60};
    const hashes = await Promise.all([__filename,teacher,'build-fresh/showdown_client.exe',
        ...['./action_trial','./campaign','../tools/tactical_teacher_smoke'].map(f=>require.resolve(f))].map(hashFile));
    const id = digest({config,hashes,stages:plan.stages});
    const limits = await resources(require('./trial.json'));
    const deadline = Date.now()+3600000;
    await fs.mkdir(dir,{recursive:true});
    const lock = await acquireRunLock(dir);
    try {
        for (const [split,count] of [['train',384],['validation',64]]) {
            const jobs = Array.from({length:count},(_,i)=>i);
            let complete = 0;
            const rows = await parallel(jobs,4,limits,deadline,async (index,lane)=>{
                const file = path.join(dir,split+index+'.json');
                const state = await resume(file,digest([id,split,index]),{});
                if (!state.text) {
                    await lane.check();
                    const validation = split === 'validation';
                    const stage = validation ? 0 : 1+Math.floor(index/64)%4;
                    const seed = mix32(48201+index+(validation?10000:0)) & 0x3fffffff;
                    const teams = order(plan.stages[stage],index*2,seed);
                    const assigned = pair(index*2);
                    if (index%2) assigned.reverse();
                    const lines = [];
                    const game = await playGame(sim,{...config,seed},index,{opponent:'random',
                        teams:assigned.map(i=>sim.Teams.pack(teams[i])),recordTeacher:line=>lines.push(line)});
                    if (game.status !== 'completed' || game.choice_rejections.length || game.coverage.tactical_fallbacks)
                        throw Error('invalid demonstration '+index+' '+(game.error ?? JSON.stringify(game.coverage)));
                    Object.assign(state,accepted(lines),{stage,seed,assigned,result:game.result.result});
                    await publish(file,state);
                }
                if (++complete%32===0) console.log(split,complete+'/'+count);
                return state;
            });
            const file = path.join(dir,split+'.jsonl');
            await fs.writeFile(file,rows.map(r=>r.text).join(''));
            await publish(path.join(dir,split+'.json'),{id,hashes,split,count,sha256:await hashFile(file),
                decisions:rows.reduce((n,r)=>n+r.decisions,0),wins:rows.filter(r=>r.result==='win').length});
        }
    } finally { await lock.release(); }
}
if (require.main === module) collect().catch(e=>{console.error(e);process.exitCode=1;});
module.exports = {dir,accepted};
