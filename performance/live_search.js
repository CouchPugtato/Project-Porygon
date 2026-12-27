'use strict';

const {Resident}=require('./resident');
const {Rollouts,InvalidBranch}=require('./rollout_pair');
const {LiveWorlds}=require('./live_worlds');
const {WeightedWorlds}=require('./weighted_worlds');
const {weightedSearch}=require('./weighted_search');
const {Field,decide}=require('./defense');
const {profiles,prepare,attribution}=require('./interventions');
const {screen}=require('./expanded_actions');
const {inferenceSeed,seedTuple}=require('../tools/counterfactual_rollout');

const executable='build-local/live-expanded/resident.exe';

async function ready(worker) {
    await worker.receive(-1,'ready');
    worker.send('expanded');
    return worker;
}

class Branches extends Rollouts {
    async branch(...args) {
        if (!this.worker) this.worker=await ready(new Resident(this.model,2,'cpu',null,{executable}));
        return super.branch(...args);
    }
}

function allocation(options,limit) {
    const [first,second]=options.scores.slice().sort((a,b)=>b-a);
    if (first-second<0.002 && options.scores.every(s=>first-s<0.005)) return 0;
    return first-second>0.12?Math.min(8,limit):limit;
}

function select(scores,base=1) {
    return scores.reduce((best,v,i)=>v>scores[best]?i:best,base);
}

async function search(workers,worlds,view,options,config,deadline,record) {
    const count=allocation(options,config.rollouts);
    if (!count) return 'equivalent';
    if (worlds.length<2) return 'insufficient worlds';
    const totals=options.commands.map(()=>0);
    const started=performance.now();
    for (let n=0;n<count;n+=workers.length) {
        await config.check();
        if (performance.now()>=deadline) break;
        // common hidden team and chance for every candidate within a replicate
        const jobs=workers.slice(0,count-n).map(async(runner,i)=>{
            const world=worlds[(n+i)%worlds.length];
            const seed=inferenceSeed(config.seed,record.index*64+n+i,7);
            try {
                return await runner.matched(world,{view,commands:options.commands},seed,Boolean((n+i)%2));
            } catch (e) {
                if (!(e instanceof InvalidBranch)) throw e;
                record.invalid=e.message;
                return null;
            }
        });
        const results=await Promise.allSettled(jobs);
        const failed=results.find(r=>r.status==='rejected');
        if (failed) throw failed.reason;
        for (const {value} of results) {
            if (!value) continue;
            record.rollouts++;
            value.scores.forEach((v,i)=>totals[i]+=v);
        }
        if (record.invalid) return 'invalid branch';
        const elapsed=performance.now()-started;
        if (performance.now()+elapsed*workers.length/record.rollouts>deadline) break;
        if (record.rollouts>=8) {
            const [a,b]=totals.slice().sort((x,y)=>y-x);
            if (a-b>1.5*Math.sqrt(record.rollouts)) break;
        }
    }
    if (record.rollouts<8 || performance.now()>deadline) return 'deadline';
    record.values=totals.map(v=>v/record.rollouts);
    return select(totals);
}

class LivePlayer extends Resident {
    player(slot,...args) {
        const agent=super.player(slot,...args);
        const {config,data,pool,model,runners}=this;
        const board=new Field(),log=[];
        const weighted=config.approximate?new WeightedWorlds(pool,seedTuple(config.seed,0,5)):null;
        const beliefs=!weighted && config.rollouts?new LiveWorlds(pool,seedTuple(config.seed,0,5)):null;
        for (const runner of runners) runner.leaf?.cache.clear();
        const records=this.records=[];
        let view,own=null,started,update,spent=0;
        return {...agent,send:msg=>{
            if (msg.type==='event') {
                board.event(msg.line);
                log.push(msg.line.startsWith('|t:|')?'|t:|':msg.line);
            }
            if (msg.type==='decision_accepted') own=msg.command.replace(/^\/choose\s+/,'');
            if (msg.type==='decision_rejected') own={rejected:msg.command.replace(/^\/choose\s+/,'')};
            agent.send(msg);
        },observeRequest:request=>{
            started=performance.now();
            const side=request.side?.id??view?.side;
            if (!side || !board.turn) throw Error('missing player perspective');
            view={side,turn:board.turn,phase:request.forceSwitch||request.wait?'switch':'move',
                ended:false,winner:null,request:structuredClone(request),log:log.slice()};
            if (beliefs) update=beliefs.update(view,own,started+config.rebuildMs);
            own=null;
            if (request.wait) spent+=performance.now()-started;
        },nextMessage:async type=>{
            const msg=await agent.nextMessage(type);
            if (type!=='action') return msg;
            const decision=decide(board,view.request,msg,data,'defense');
            const teacher=decision?.index>=0?msg.options[decision.index].command:msg.command;
            const record={index:records.length,turn:view.turn,native:msg.options.length,rollouts:0,
                worlds:beliefs?.worlds.length??0,update,eligible:false,reason:'no disagreement'};
            records.push(record);
            let command=teacher;
            const agreement=teacher===msg.command;
            const profile=profiles[config.integration];
            if (!agreement || profile?.agreement && decision && view.phase==='move') {
                record.reason='no screen';
                const options=screen(view,msg,[msg.command,teacher],data,model,
                    profile?prepare(view,config,agreement):undefined);
                if (options) {
                    record.eligible=true;
                    record.legal=options.legal;
                    const deadline=started+Math.min(config.decisionMs,config.gameMs-spent);
                    const reference=agreement?0:select(options.scores.slice(0,5));
                    if (profile) {
                        record.tactical=options.commands[reference];
                        record.agreement=agreement;
                    }
                    let result=reference;
                    if (weighted) {
                        command=options.commands[reference];
                        record.update=weighted.update(view,Math.min(started+config.rebuildMs,deadline));
                        record.worlds=weighted.worlds.length;
                        record.reference=reference;
                        config.audit?.(view,weighted.worlds,command,record);
                        if (config.rollouts)
                            result=await weightedSearch(runners,weighted,view,options,config,deadline,record,reference);
                    } else if (beliefs) {
                        result=await search(runners,beliefs.worlds,view,options,config,deadline,record);
                    }
                    if (typeof result==='number') {
                        record.reason=config.rollouts?'rollout':'screen';
                        record.choice=result;
                        command=options.commands[result];
                    } else record.reason=result;
                }
            }
            if (config.endgame && view.phase==='move'&&!record.eligible && msg.options.length>1 && config.endgame(view)) {
                const deadline=started+Math.min(config.decisionMs,config.gameMs-spent);
                const commands=[...new Set([command,...msg.options.map(o=>o.command)])];
                record.update=weighted.update(view,Math.min(started+config.rebuildMs,deadline));
                record.worlds=weighted.worlds.length;
                config.audit?.(view,weighted.worlds,command,record);
                const choice=await config.review(runners,view,{commands},config,deadline,record,0);
                if (choice) {
                    command=commands[choice];
                    record.reason='endgame';
                }
            }
            if (profile) {
                record.detail=attribution(view,teacher,msg.command,command,record);
                if (!decision) record.detail.agreement=null;
                config.inspect?.(view,record);
            }
            record.changed=command!==teacher;
            record.ms=performance.now()-started;
            spent+=record.ms;
            if (command===msg.command) return msg;
            const index=msg.options.findIndex(o=>o.command===command);
            if (index<0) throw Error('missing native action');
            this.send(['pick',slot,msg.request_id,index].join(' '));
            return {...msg,...msg.options[index]};
        }};
    }
    async close() {
        await Promise.all([super.close(),...this.runners.flatMap(r=>[r.close(),r.leaf?.close()])]);
    }
}

async function start(parent,data,pool,model,config) {
    if (config.integration && (!profiles[config.integration] || !config.preference || !config.approximate ||
        config.rollouts!==4 || config.calibration?.length!==4)) throw Error('invalid intervention configuration');
    if (!(config.approximate?[0,4,8,16]:[0,8,16,32]).includes(config.rollouts) || !Number.isInteger(config.width) || config.width<1 ||
        config.width>2 || ![config.decisionMs,config.rebuildMs,config.gameMs].every(v=>Number.isFinite(v)&&v>0) ||
        config.gameMs>35000 || config.decisionMs>config.gameMs || config.rebuildMs>config.decisionMs)
        throw Error('invalid live budget');
    const player=new LivePlayer(parent,1,'cpu',null,{executable,mixInference:true});
    const runners=Array.from({length:config.rollouts?config.width:0},()=>new Branches(parent,data));
    Object.assign(player,{data,pool,model,config,runners});
    try {
        await ready(player);
        if (config.net) {
            const {Leaf}=require('./strategy_leaf');
            for (const runner of runners) {
                runner.leaf=new Leaf(parent,config.net);
                await runner.leaf.start();
            }
        }
        return player;
    } catch (error) {
        await player.close();
        throw error;
    }
}
module.exports={Branches,start,search,allocation,select,executable};

