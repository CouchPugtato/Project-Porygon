'use strict';

const fs=require('node:fs/promises');
const {Resident,pairedSeed}=require('./resident');
const {Field,decide}=require('./defense');
const {describe}=require('./correction_features');
const {models}=require('./search_data');
const {settings}=require('./forecast_player');
const {verified}=require('./native');
const {dir}=require('./soft_examples');
const {parallel,resources}=require('./scheduler');
const {hashFile}=require('../tools/tactical_teacher_smoke');
const {acquireRunLock}=require('../tools/counterfactual_rollout');
const {digest,publish,read}=require('../tools/entity_trial');

const executable='build-local/residual/resident.exe';
const root='models/diagnostics/run_0511_corrections';

async function replay(worker,game,data,check) {
    const agent=worker.player(0,pairedSeed(game.seed,game.index));
    const board=new Field(),rows=[];
    let request,msg,n=0;
    await agent.start();
    for (const line of game.text.trim().split('\n')) {
        const event=JSON.parse(line);
        if (event.type==='event') board.event(event.line);
        if (event.type==='decision_accepted') {
            const label=game.labels[n++];
            if (label.original!==msg.command || label.request!==msg.request_id) throw Error('parent replay mismatch');
            const input=describe(board,request,msg);
            if (Boolean(input)!==Boolean(label.candidates.length)) throw Error('eligibility mismatch');
            if (input) {
                const {gate,rows:options}=input;
                const y=options.findIndex(r=>r.command===event.command);
                if (y<0 || Boolean(y)!==label.changed || options.length!==label.candidates.length ||
                    options.some((r,i)=>r.command!==label.candidates[i].command)) throw Error('candidate mismatch');
                const scores=label.candidates.map(c=>c.rank);
                const row={embedding:msg.embedding,gate,x:options.map(o=>o.x),y,scores,
                    switches:options.map(o=>o.command.includes('switch')),turn:board.turn};
                if (check) {
                    const decision=decide(board,request,msg,data,'defense');
                    const chosen=decision.index<0?msg:msg.options[decision.index];
                    row.repeat=chosen.command===event.command;
                    // change the proposal while holding the public position fixed
                    const next=msg.options.find(o=>o.command!==msg.command);
                    const alt=decide(board,request,{...msg,...next},data,'defense');
                    const other=alt?.index>=0?msg.options[alt.index]:next;
                    row.alternate=other.command===event.command;
                }
                rows.push(row);
            }
            if (label.changed) {
                const index=msg.options.findIndex(o=>o.command===event.command);
                if (index<0) throw Error('illegal label');
                worker.send('pick 0 '+msg.request_id+' '+index);
            }
        }
        agent.send(event);
        if (event.type==='request') {request=event.payload;msg=await agent.nextMessage('action');}
        if (event.type==='battle_end') await agent.nextMessage('episode_complete');
    }
    if (n!==game.labels.length) throw Error('incomplete replay');
    return rows;
}

async function main() {
    const parents=await models(),data=await settings();
    const source=await verified(dir+'/pilot.json');
    if (source.mode!=='defense') throw Error('unexpected teacher');
    const hashes=await Promise.all([executable,__filename,require.resolve('./correction_features')].map(hashFile));
    const id=digest([parents,data.id,source,hashes]);
    await fs.mkdir(root,{recursive:true});
    const lock=await acquireRunLock(root);
    try {
        const reports=await parallel(parents,3,await resources(require('./trial.json')),Date.now()+3600000,async(model,lane)=>{
            const worker=new Resident(model,1,'cpu',null,{executable});
            const totals=[];
            try {
                await worker.receive(-1,'ready');
                worker.send('residual');
                for (let block=0;block<=source.blocks;block++) {
                    const path='/block_'+block+'_'+lane.index+'.json';
                    const raw=await verified(dir+path);
                    const key=digest([raw.id,id,raw.games.map(g=>[g.seed,g.index])]);
                    if (await read(root+path)) {
                        const saved=await verified(root+path);
                        if (saved.key!==key) throw Error('changed correction input');
                        totals.push(saved.count);
                        continue;
                    }
                    const rows=[];
                    for (const game of raw.games) {
                        await lane.check();
                        rows.push(...await replay(worker,game,data,!block));
                    }
                    await publish(root+path,{key,rows,count:rows.length});
                    totals.push(rows.length);
                }
            } finally {await worker.close();}
            return totals;
        });
        await publish(root+'/data.json',{id,hashes,reports,parents});
        console.log(reports);
    } finally {await lock.release();}
}
if (require.main===module) main().catch(e=>{console.error(e);process.exitCode=1;});
module.exports={root,executable,replay};
