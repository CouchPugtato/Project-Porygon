'use strict';

const fs=require('node:fs/promises');
const {gzipSync,gunzipSync}=require('node:zlib');
const {Resident,pairedSeed}=require('./resident');
const {Field}=require('./defense');
const {relations}=require('./relations');
const {models}=require('./search_data');
const {dir}=require('./soft_examples');
const {verified}=require('./native');
const {hashFile}=require('../tools/tactical_teacher_smoke');
const {parallel,resources}=require('./scheduler');
const {acquireRunLock}=require('../tools/counterfactual_rollout');
const {digest,publish,read}=require('../tools/entity_trial');

const root='models/diagnostics/run_0516_relations';
const executable='build-local/relations/resident.exe';

// targets use only events between this choice and the next request
function outcomes(events,id) {
    let damage=0,survived=1,target=null;
    for (const line of events) {
        const [,kind,user='',detail='',aim='']=line.split('|');
        if (kind==='-damage' && user.startsWith(id)) damage=1;
        if (kind==='faint' && user.startsWith(id)) survived=0;
        if (kind==='move' && !user.startsWith(id) && aim.startsWith(id) && target===null)
            target=Number(aim[2]==='a');
    }
    return [damage,survived,target];
}

async function extract(worker,game,lane) {
    const agent=worker.player(0,pairedSeed(game.seed,game.index));
    await agent.start();
    const board=new Field(),rows=[];
    let n=0,request,msg;
    const events=game.text.trim().split('\n').map(line=>JSON.parse(line));
    for (const [i,event] of events.entries()) {
        if (event.type==='event') board.event(event.line);
        if (event.type==='decision_accepted') {
            const label=game.labels[n++];
            if (msg.command!==label.original || msg.request_id!==label.request) throw Error('parent proposal mismatch');
            const input=relations(board,request,msg);
            if (!!input!==!!label.candidates.length) throw Error('eligibility mismatch');
            if (input) {
                const {candidates,gate,probes}=input;
                const y=candidates.findIndex(c=>c.command===event.command);
                if (y<0 || candidates.length!==label.candidates.length ||
                    candidates.some((c,k)=>c.command!==label.candidates[k].command ||
                        c.edges.some(e=>!e.every(Number.isFinite)))) throw Error('invalid candidates');
                const after=[];
                for (let j=i+1;events[j]?.type==='event';j++) after.push(events[j].line);
                const layers=msg.layers.map(layer=>layer.flat());
                rows.push({lane,game:game.seed+'/'+game.index,turn:board.turn,candidates,gate,probes,y,
                    scores:label.candidates.map(c=>c.rank),aux:outcomes(after,request.side.id),
                    layers:[...layers,msg.embedding,msg.memory]});
                if (y) worker.send('pick 0 '+msg.request_id+' '+candidates[y].index);
            }
        }
        agent.send(event);
        if (event.type==='request') {request=event.payload;msg=await agent.nextMessage('action');}
        if (event.type==='battle_end') await agent.nextMessage('episode_complete');
    }
    if (n!==game.labels.length) throw Error('incomplete game');
    return rows;
}

async function load(block,lane) {
    const path=root+'/'+block+'_'+lane;
    const meta=await verified(path+'.json');
    if (meta.sha!==await hashFile(path+'.gz')) throw Error('corrupt relation data');
    return JSON.parse(gunzipSync(await fs.readFile(path+'.gz')));
}

async function save(block,lane,key,rows,count) {
    const path=root+'/'+block+'_'+lane;
    await fs.writeFile(path+'.gz',gzipSync(JSON.stringify(rows),{level:1}));
    await publish(path+'.json',{key,count,eligible:rows.length,sha:await hashFile(path+'.gz')});
}

async function main() {
    const parents=await models();
    const sources=await Promise.all([executable,__filename,require.resolve('./relations'),require.resolve('./correction_features'),
        require.resolve('./defense'),require.resolve('./position')].map(hashFile));
    const id=digest([parents,sources]);
    await fs.mkdir(root,{recursive:true});
    const lock=await acquireRunLock(root);
    try {
        await parallel(parents,3,await resources(require('./trial.json')),Date.now()+3600000,async(model,lane)=>{
            const worker=new Resident(model,1,'cpu',null,{executable});
            try {
                await worker.receive(-1,'ready');
                worker.send('relations');
                for (let b=0;b<=10;b++) {
                    const source=await verified(dir+'/block_'+b+'_'+lane.index+'.json');
                    const key=digest([id,source]);
                    const file=root+'/'+b+'_'+lane.index+'.json';
                    if (await read(file)) {
                        if ((await verified(file)).key!==key) throw Error('stale data');
                        await load(b,lane.index);
                        continue;
                    }
                    const rows=[];
                    for (const game of source.games) {
                        await lane.check();
                        rows.push(...await extract(worker,game,lane.index));
                    }
                    await save(b,lane.index,key,rows,source.games.reduce((n,g)=>n+g.decisions,0));
                    console.log(b,lane.index,rows.length);
                }
            } finally {await worker.close();}
        });
        await publish(root+'/data.json',{id,parents,sources});
    } finally {await lock.release();}
}

if (require.main===module) main().catch(e=>{console.error(e);process.exitCode=1;});
module.exports={load,save,extract,root,executable,outcomes};
