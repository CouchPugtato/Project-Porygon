'use strict';

const {Dex}=require('../external/pokemon-showdown/dist/sim');
const {Field,decide,reserve,hit}=require('./defense');
const rules=require('./forecast');
const {Resident}=require('./resident');
const {verified}=require('./native');
const {file}=require('./response_fit');
const {file:valueFile}=require('./search_value');
const {hashFile}=require('../tools/tactical_teacher_smoke');
const {digest}=require('../tools/entity_trial');

const executable='build-local/defense/resident.exe';

async function settings() {
    const hashes=await Promise.all([executable,file,valueFile,__filename,'build-fresh/showdown_client.exe',
        ...['./defense','./forecast','./resident','./position','./turn_search','./response_fit','./search_value',
            '../tools/tactical_teacher_smoke','../tools/counterfactual_rollout'].map(x=>require.resolve(x))].map(hashFile));
    return {...await verified(file),weights:(await verified(valueFile)).weights,id:digest(hashes)};
}

function replacement(board,request,msg,record) {
    if (!request.forceSwitch?.some(Boolean) || msg.options.length<2) return null;
    const own=board.sides[request.side.id],foe=board.sides[request.side.id==='p1'?'p2':'p1'];
    const values=new Map();
    function score(k) {
        if (values.has(k)) return values.get(k);
        const m=reserve(request.side.pokemon[k]);
        const team={...own,active:[],screens:own.screens??new Set()};
        rules.replace(team,0,m);
        let v=team.active[0].hp;
        for (const target of foe.active.filter(m=>m.hp)) {
            const attacks=target.moves.map(name=>Dex.moves.get(name));
            if (attacks.length<4) for (const type of target.types)
                attacks.push({type,category:target.stats.atk>target.stats.spa?'Physical':'Special',basePower:80});
            const worst=Math.max(0,...attacks.map(a=>rules.estimate(board,target,m,a,team)));
            const best=Math.max(0,...m.moves.map(name=>rules.estimate(board,m,target,Dex.moves.get(name),foe)));
            v+=0.3*Math.min(target.hp,best)-0.45*Math.min(1,worst);
        }
        values.set(k,v);
        return v;
    }
    const rows=msg.options.map((o,index)=>{
        const total=[...o.command.matchAll(/switch (\d+)/g)].reduce((v,m)=>v+score(Number(m[1])-1),0);
        return {index,mean:total,rank:total+0.03*Math.max(-5,o.logp)};
    });
    const base=rows.find(r=>msg.options[r.index].command===msg.command);
    if (!base) return null;
    record?.(rows);
    const top=rows.reduce((a,b)=>a.rank>b.rank?a:b);
    return {index:top.rank-base.rank>0.15?top.index:-1,kind:'replacement'};
}

class Planner extends Resident {
    player(slot,...args) {
        const agent=super.player(slot,...args);
        const board=this.enhanced?new rules.Evidence(this.data.net):new Field();
        const lines=this.lines=[],labels=this.labels=[];
        const stats=this.stats={searched:0,changed:0,support:0,replacement:0};
        let request;
        return {...agent,send:msg=>{
            if (this.record) lines.push(JSON.stringify(msg));
            if (msg.type==='event') board.event(msg.line);
            if (msg.type==='request') {
                request=msg.payload;
                board.observe?.(request);
            }
            agent.send(msg);
        },nextMessage:async type=>{
            const msg=await agent.nextMessage(type);
            if (type!=='action') return msg;
            let candidates=[];
            const record=this.record?rows=>{candidates=rows.map(({index,rank,mean})=>{
                const {action,action2,command}=index<0?msg:msg.options[index];
                if (!Number.isFinite(rank+mean)) throw Error('nonfinite search score');
                return {action,action2,command,rank,mean};
            });}:null;
            const decision=this.enhanced && request.forceSwitch?replacement(board,request,msg,record):
                decide(board,request,msg,{...this.data,record,rules:this.enhanced?rules:null},'defense');
            const changed=decision?.index>=0;
            if (this.record) labels.push({request:msg.request_id,changed,original:msg.command,candidates});
            if (decision) stats.searched++;
            if (!changed) return msg;
            stats.changed++;
            if (decision.kind==='support'||decision.kind==='replacement') stats[decision.kind]++;
            this.send(['pick',slot,msg.request_id,decision.index].join(' '));
            return {...msg,...msg.options[decision.index]};
        }};
    }
}

async function start(model,mode,data,record=false) {
    const Player=mode==='raw'?Resident:Planner;
    const agent=new Player(model,1,'cpu',null,{executable,mixInference:true});
    await agent.receive(-1,'ready');
    Object.assign(agent,{data,record,enhanced:mode==='forecast'});
    if (mode!=='raw') agent.send('defense');
    return agent;
}

module.exports={settings,start,replacement,executable};
