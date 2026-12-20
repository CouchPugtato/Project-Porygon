'use strict';

const fs=require('node:fs/promises');
const {verified}=require('./native');
const {Resident}=require('./resident');
const {Rollouts,InvalidBranch}=require('./rollout_pair');
const {StrategyBoard,strategic,fromView}=require('./strategy_features');
const {WeightedWorlds}=require('./weighted_worlds');
const {root,seedFor,blocks,games,split}=require('./strategy_data');
const {settings}=require('./forecast_player');
const {prior}=require('./rollout_world');
const {models}=require('./search_data');
const {parallel,resources}=require('./scheduler');
const {digest,publish}=require('../tools/entity_trial');
const {hashFile}=require('../tools/tactical_teacher_smoke');
const {acquireRunLock,inferenceSeed,seedTuple}=require('../tools/counterfactual_rollout');
const {FORMAT}=require('../tools/position_simulator');

const dir='models/diagnostics/run_0538_strategy_samples';
const executable='build-local/live-expanded/resident.exe';

class Encoder {
    constructor(parent) {
        this.worker=new Resident(parent,1,'cpu',null,{executable});
    }
    async start() {
        await this.worker.receive(-1,'ready');
        this.worker.send('residual');
    }
    async read(view) {
        const player=this.worker.player(0,117);
        await player.start();
        const send=(type,data)=>player.send({battle_id:'probe',type,...data});
        send('battle_start',{format:FORMAT,is_doubles:true});
        let seq=0;
        for (const line of view.log) if (line) send('event',{line,seq:++seq});
        const request_id=++seq;
        send('request',{request_id,payload:view.request});
        const msg=await player.nextMessage('action');
        const {command,action,action2,embedding}=msg;
        send('decision_accepted',{request_id,command,action,action2});
        send('terminal',{result:'draw',reward:0});
        send('battle_end',{});
        await player.nextMessage('episode_complete');
        if (embedding?.length!==128 || !embedding.every(Number.isFinite)) throw Error('missing encoder output');
        return msg;
    }
    close() {return this.worker.close();}
}

function positions(game) {
    const board=new StrategyBoard(),log=[],rows=[];
    for (const event of game.trace) {
        if (typeof event==='string') {
            if (event.startsWith('|')) {board.event(event);log.push(event);}
        } else if (event.active) {
            const view={side:event.side.id,request:event,log:log.slice(),phase:'move',turn:board.turn,ended:false,winner:null};
            rows.push({view,x:strategic(board,event)});
        }
    }
    return rows;
}

async function pair(runner,encoder,pool,view,msg,seed) {
    if (!view.request.active.every(m=>m?.moves?.length)) return null;
    const commands=[...new Set(msg.options.map(o=>o.command))].slice(0,2);
    if (commands.length!==2) return null;
    const beliefs=new WeightedWorlds(pool,seedTuple(seed,1,9));
    if (beliefs.update(view,performance.now()+400).effective<3) return null;
    const world=beliefs.worlds[0];
    const result=[];
    const horizon=1+(seed%2);
    for (const command of commands) {
        let leaf;
        const observe={advance(){},inspect(v) {
            if (!leaf && v.phase==='move' && v.turn>=view.turn+horizon) leaf=v;
        }};
        const branch=await runner.branch(world.position,view.side,command,seed,observe);
        if (!leaf) return null;
        result.push({x:fromView(leaf),embedding:(await encoder.read(leaf)).embedding,y:branch.score,reply:branch.reply});
    }
    if (result[0].reply!==result[1].reply) throw Error('opponent observed a candidate action');
    return result;
}

async function extract(source,encoder,runner,pool,check) {
    const rows=[],pairs=[];
    let rejected=0;
    for (const [n,game] of source.games.entries()) {
        await check();
        const steps=positions(game);
        const seed=inferenceSeed(53801,source.seed+game.index,3);
        const chosen=seed%Math.max(1,steps.length-2);
        const group=[];
        for (const [i,{view,x}] of steps.entries()) {
            const msg=await encoder.read(view);
            group.push({x,embedding:msg.embedding,y:game.score,turn:view.turn});
            if (n%3===0 && i===chosen) {
                try {
                    const example=await pair(runner,encoder,pool,view,msg,seed);
                    if (example) pairs.push(example);
                    else rejected++;
                } catch (e) {
                    if (!(e instanceof InvalidBranch)) throw e;
                    rejected++;
                }
            }
        }
        if (!group.length) throw Error('no observed decision');
        rows.push(group);
    }
    return {rows,pairs,rejected};
}

async function existing(file) {
    const stat=await fs.stat(file).catch(e=>{if (e.code!=='ENOENT') throw e;});
    if (stat) return verified(file);
}

async function run() {
    await fs.mkdir(dir,{recursive:true});
    const lock=await acquireRunLock(dir);
    try {
        const parents=await models(),data=await settings(),pool=await prior();
        const hashes=await Promise.all([__filename,executable,require.resolve('./strategy_features'),
            require.resolve('./rollout_pair'),require.resolve('./weighted_worlds')].map(hashFile));
        const jobs=Array.from({length:blocks},(_,b)=>parents.map((_,i)=>({i,b,seed:seedFor(i,b)}))).flat();
        const start=Date.now();
        let done=0;
        const files=await parallel(jobs,1,await resources(require('./trial.json')),start+7200000,async({i,b,seed},lane)=>{
            const path=root+'/'+seed+'.json',out=dir+'/'+seed+'.json';
            while (true) {
                await lane.check();
                const ready=await existing(path);
                if (ready?.games.length===games) break;
                await new Promise(resolve=>setTimeout(resolve,2000));
            }
            const source=await verified(path);
            if (source.seed!==seed || source.split!==split(b)) throw Error('wrong source');
            const hash=await hashFile(path);
            const id=digest([hash,hashes,parents[i],data.id,pool.hash]);
            const saved=await existing(out);
            if (saved && saved.id!==id) throw Error('stale sample block');
            if (!saved) {
                const encoder=new Encoder(parents[i]),runner=new Rollouts(parents[i],data);
                try {
                    await encoder.start();
                    const sample=await extract(source,encoder,runner,pool,lane.check);
                    await publish(out,{id,...sample});
                } finally {await Promise.all([encoder.close(),runner.close()]);}
            }
            const elapsed=(Date.now()-start)/1000;
            done++;
            if (done%3===0) console.log('samples',done,'of',jobs.length,Math.round(elapsed)+'s','eta',Math.round(elapsed*(jobs.length-done)/done)+'s');
            return {seed,id,hash,split:source.split};
        });
        const manifest=await verified(root+'/manifest.json');
        if (files.some((f,i)=>f.hash!==manifest.sources[i].hash)) throw Error('source changed');
        await publish(dir+'/manifest.json',{files,hashes});
    } finally {await lock.release();}
}
if (require.main===module) run().catch(e=>{console.error(e.stack.slice(0,950));process.exitCode=1;});
module.exports={Encoder,positions,dir};

