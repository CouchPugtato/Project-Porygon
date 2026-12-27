'use strict';

const {Resident}=require('./resident');
const {features}=require('./position');
const {predict}=require('./search_value');
const {Field,decide}=require('./defense');
const {executable}=require('./forecast_player');
const {inferenceSeed,seedTuple}=require('../tools/counterfactual_rollout');
const {FORMAT,restorePosition,pendingSides,playerObservation}=require('../tools/position_simulator');
const {PRNG}=require('../external/pokemon-showdown/dist/sim/prng');
const {digest}=require('../tools/entity_trial');

class InvalidBranch extends Error {}

function choiceReason(message) {
    if (/trapped/i.test(message)) return 'trapped';
    if (/disabled/i.test(message)) return 'disabled';
    if (/target/i.test(message)) return 'target';
    if (/switch/i.test(message)) return 'switch';
    return 'other';
}

class Continuation {
    constructor(worker,slot,seed,data) {
        this.worker=worker;
        this.slot=slot;
        this.id='p'+(slot+1);
        this.data=data;
        this.seed=seed;
        this.board=new Field();
        this.agent=worker.player(slot,inferenceSeed(seed,0,slot)||1);
        this.log=0;
        this.sequence=0;
        this.commands=[];
    }
    send(type,fields={}) {
        this.agent.send({type,battle_id:'branch',...fields});
    }
    async begin() {
        await this.agent.start();
        this.send('battle_start',{format:FORMAT,is_doubles:true});
    }
    async choose(view,override,record) {
        for (const line of view.log.slice(this.log)) {
            if (!line) continue;
            this.board.event(line);
            this.send('event',{line,seq:++this.sequence});
        }
        this.log=view.log.length;
        const n=++this.sequence;
        const key=view.turn*8+(view.phase==='switch'?1:0);
        this.worker.send('continuation '+this.slot+' '+(inferenceSeed(this.seed,key,this.slot)||1));
        this.send('request',{request_id:n,payload:view.request});
        const msg=await this.agent.nextMessage('action');
        let index=-1;
        if (override) {
            index=msg.options.findIndex(o=>o.command===override);
            if (index<0 && msg.command!==override) throw new InvalidBranch('outside legal shortlist');
        } else {
            if (typeof this.response==='function') index=this.response(this.board,view.request,msg,this.data);
            else if (this.response!=='raw') index=decide(this.board,view.request,msg,this.data,this.response??'defense')?.index??-1;
        }
        if (index>=0) this.worker.send('pick '+this.slot+' '+n+' '+index);
        const {command,action,action2}=index<0?msg:msg.options[index];
        this.pending={request_id:n,command,action,action2};
        record?.(view,this.board,msg,command);
        return command.replace(/^\/choose\s+/,'');
    }
    finish(accepted) {
        this.send(accepted?'decision_accepted':'decision_rejected',this.pending);
        if (accepted) this.commands.push(this.pending.command);
        this.pending=null;
    }
    async submit(battle,choice,fixed,stats) {
        for (let attempt=0;attempt<3;attempt++) {
            try {
                if (!battle.choose(this.id,choice)) throw new InvalidBranch('choice rejected');
                this.finish(true);
                return choice;
            } catch (e) {
                if (!/^\[(Invalid|Unavailable) choice\]/i.test(e.message)) throw e;
                const reason=choiceReason(e.message);
                if (fixed || !e.message.startsWith('[Unavailable choice]') || attempt===2)
                    throw new InvalidBranch((fixed?'root ':'continuation ')+reason);
                this.finish(false);
                stats[reason]=(stats[reason]??0)+1;
                choice=await this.choose(playerObservation(battle,this.id));
            }
        }
    }
    async end(reward) {
        this.send('terminal',{result:reward===1?'win':reward===-1?'loss':'draw',reward});
        this.send('battle_end');
        await this.agent.nextMessage('episode_complete');
    }
}

class Rollouts {
    constructor(model,data) {
        this.model=model;
        this.data=data;
        this.retries={};
    }
    async close() {
        const worker=this.worker;
        this.worker=null;
        await worker?.close();
    }
    async branch(position,side,command,seed,observer) {
        if (!this.worker) {
            this.worker=new Resident(this.model,2,'cpu',null,{executable});
            await this.worker.receive(-1,'ready');
            this.worker.send('defense');
        }
        const battle=restorePosition(position,{mode:'sample',seed:seedTuple(seed,0,11).split(',').map(Number)});
        const agents=[0,1].map(i=>new Continuation(this.worker,i,seed,this.data));
        const first=side==='p1'?0:1;
        try {
            await Promise.all(agents.map(a=>a.begin()));
            let limit=battle.turn+(this.horizon??Infinity);
            let extended=false;
            let boundary=0,previous=0;
            while (!battle.ended) {
                agents[1-first].response=boundary===0?this.response:undefined;
                if (battle.turn>=limit && battle.requestState==='move') {
                    // only the acting perspective for a truncated trajectory
                    const view=playerObservation(battle,side);
                    let score;
                    if (this.leaf) {
                        const result=await this.leaf.evaluate(view);
                        if (result.cached) this.record.cacheHits++;
                        if (this.extend && !extended && result.unstable && result.score>0.2 && result.score<0.8) {
                            extended=true;
                            this.record.extensions++;
                            limit++;
                            continue;
                        }
                        score=result.score;
                    } else {
                        const board=new Field();
                        for (const line of view.log) if (line) board.event(line);
                        score=predict(this.data.weights,features(board.view(view.request)));
                    }
                    if (!Number.isFinite(score)) throw new InvalidBranch('unavailable leaf');
                    await Promise.all(agents.map(a=>a.end(0)));
                    return {score,turns:battle.turn,reply:agents[1-first].commands[0],trace:digest(agents.map(a=>a.commands))};
                }
                if (++boundary>96) throw new InvalidBranch('turn limit');
                const pending=pendingSides(battle);
                if (!pending.length) throw new InvalidBranch('no pending request');
                // align chance at each new turn even when replacement requests diverge
                if (battle.turn!==previous) {
                    previous=battle.turn;
                    battle.prng=new PRNG(seedTuple(seed,battle.turn,12));
                }
                const choices=await Promise.all(pending.map(id=>{
                    const a=agents[Number(id[1])-1];
                    return a.choose(playerObservation(battle,id),boundary===1&&id===side?command:null,id===side?observer?.inspect:null);
                }));
                const accepted={};
                for (const [i,id] of pending.entries()) {
                    const actor=agents[Number(id[1])-1];
                    accepted[id]=await actor.submit(battle,choices[i],boundary===1&&id===side&&command,this.retries);
                }
                observer?.advance(accepted);
            }
            const score=battle.winner?Number(battle.winner===battle.getSide(side).name):0.5;
            await Promise.all(agents.map((a,i)=>a.end((i===first?1:-1)*(score*2-1))));
            return {score,turns:battle.turn,reply:agents[1-first].commands[0],trace:digest(agents.map(a=>a.commands))};
        } catch (e) {
            await this.close();
            throw e;
        } finally {battle.destroy();}
    }
    async matched(world,row,seed,reverse=false,repeat=false) {
        const commands=[...new Set(row.commands)];
        const results=new Map();
        for (const cmd of reverse?[...commands].reverse():commands)
            results.set(cmd,await this.branch(world.position,row.view.side,cmd,seed));
        if (new Set([...results.values()].map(r=>r.reply)).size!==1) throw Error('opponent observed root action');
        if (repeat) {
            const check=await this.branch(world.position,row.view.side,commands[0],seed);
            if (digest(check)!==digest(results.get(commands[0]))) throw Error('replay mismatch');
        }
        return {seed,roster:world.roster,reply:results.get(commands[0]).reply,scores:row.commands.map(c=>results.get(c).score),
            turns:commands.map(c=>results.get(c).turns),branches:commands.length+Number(repeat)};
    }
}
module.exports={Rollouts,InvalidBranch,choiceReason};

