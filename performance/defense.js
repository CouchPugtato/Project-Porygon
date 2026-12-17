'use strict';

const {Dex}=require('../external/pokemon-showdown/dist/sim');
const {Board,features}=require('./position');
const {predict}=require('./search_value');
const {damage}=require('./turn_search');
const {inputs,forward}=require('./response_fit');

const shields=new Set(['protect','detect','spikyshield','banefulbunker','burningbulwark','silktrap','kingsshield']);
const spread=m=>m.target==='allAdjacent'||m.target==='allAdjacentFoes';

class Field extends Board {
    constructor() {
        super();
        this.effects=new Set();
        this.weather='';
    }
    event(line) {
        super.event(line);
        const [,kind,user='',name='']=line.split('|');
        const effect=Dex.toID((kind.startsWith('-side')?name:user).replace(/^move: /,''));
        if (kind==='-weather') this.weather=user;
        if (kind==='-fieldstart') this.effects.add(effect);
        if (kind==='-fieldend') this.effects.delete(effect);
        const team=this.sides[user.slice(0,2)];
        if (!team) return;
        const screens=team.screens??=new Set();
        if (kind==='-sidestart') screens.add(effect);
        if (kind==='-sideend') screens.delete(effect);
        const mon=team.active[Number(user[2]==='b')];
        if (!mon) return;
        if (kind==='switch'||kind==='drag') mon.chain=0;
        if (kind==='move') {
            mon.chain=shields.has(Dex.toID(name))?(mon.last===this.turn-1?mon.chain:0)+1:0;
            mon.last=this.turn;
        }
        if (kind==='-fail') mon.chain=0;
    }
}

function reserve(row) {
    const [health,status]=row.condition.split(' ');
    const [hp,max]=health.split('/').map(Number);
    const species=Dex.species.get(row.details.split(',')[0]);
    return {stats:row.stats,boosts:{},hp:hp/max,max,status,ability:row.ability,item:row.item,
        types:row.terastallized?[row.terastallized]:species.types,level:Number(row.details.match(/, L(\d+)/)?.[1]??100),
        moves:row.moves};
}

function speed(mon,team) {
    const b=mon.boosts.spe??0;
    return mon.stats.spe*(b>0?1+b/2:2/(2-b))*(team.screens?.has('tailwind')?2:1)*
        (mon.status==='par'?0.5:1)*(mon.item==='choicescarf'?1.5:1);
}

function hit(board,user,target,move,team) {
    const {weather,effects}=board;
    if (target.ability==='levitate' && move.type==='Ground') return 0;
    let amount=damage(user,target,move);
    if (weather==='RainDance') amount*=move.type==='Water'?1.5:move.type==='Fire'?0.5:1;
    if (weather==='SunnyDay') amount*=move.type==='Fire'?1.5:move.type==='Water'?0.5:1;
    if (team.screens?.has('auroraveil')||team.screens?.has(move.category==='Physical'?'reflect':'lightscreen')) amount*=2/3;
    if (!user.types.includes('Flying') && user.ability!=='levitate' &&
        effects.has(({Grass:'grassyterrain',Electric:'electricterrain',Psychic:'psychicterrain'})[move.type])) amount*=1.3;
    if (move.priority>0 && effects.has('psychicterrain') && !target.types.includes('Flying') && target.ability!=='levitate') return 0;
    if (user.item==='lifeorb') amount*=1.3;
    return amount;
}

function parse(command,request,bench,rules) {
    const parts=command.replace(/^\/choose /,'').split(/,\s*/);
    if (parts.length!==2) return null;
    const result=[];
    for (const [i,part] of parts.entries()) {
        const [kind,n,target,extra]=part.split(' ');
        if (kind==='switch' && bench[n-1]) {result.push({switch:bench[n-1]});continue;}
        if (kind!=='move'||extra) return null;
        const move=Dex.moves.get(request.active[i]?.moves[n-1]?.id);
        if (shields.has(move.id)) result.push({shield:true});
        else if (rules?.support.has(move.id)) result.push({move,support:true});
        else if (move.basePower && (target==='1'||target==='2'||(!target&&(move.target==='allAdjacentFoes'||rules && move.target==='allAdjacent'))))
            result.push({move,j:Number(target??1)-1});
        else return null;
    }
    return result;
}

function draw(p,r) {
    for (let i=0;i<p.length;i++) if ((r-=p[i])<=0) return i;
    return p.length-1;
}

function pool(mon,data) {
    const seen=mon.moves.map(id=>Dex.moves.get(id));
    const hidden=new Map();
    if (seen.length<4) for (const type of mon.types)
        for (const [id,count] of Object.entries(data.moves[type]??{}))
            if (!seen.some(m=>m.id===id)) hidden.set(id,(hidden.get(id)??0)+count);
    const total=[...hidden.values()].reduce((a,b)=>a+b,0);
    const p=[...hidden.values()].map(n=>n/total),ids=[...hidden.keys()];
    return r=>{
        const choices=seen.filter(m=>m.basePower);
        if (ids.length) choices.push(Dex.moves.get(ids[draw(p,r)]));
        if (!choices.length || seen.length<3) for (const type of mon.types)
            choices.push({type,category:mon.stats.atk>mon.stats.spa?'Physical':'Special',
                priority:0,basePower:80,accuracy:100,target:'normal'});
        return choices;
    };
}

function best(user,moves,targets,aim,amount) {
    let best=null,score=-1;
    for (const move of moves) {
        const both=spread(move);
        for (let j=0;j<(both?1:2);j++) {
            let value=0;
            for (let k=0;k<2;k++) if (both||j===k) {
                const m=targets[k],d=amount(user,m,move);
                value+=Math.min(m.hp,d)+(m.hp && d*0.92>=m.hp?0.5:0);
            }
            if (aim===(both?2:j)) value+=1;
            if (value>score) {best={move,j};score=value;}
        }
    }
    return best;
}

function simulate(ctx,row,world) {
    const {view,board,weights,amount,continuation}=ctx;
    const teams=view.map(t=>({...t,active:t.active.map(m=>({...m}))}));
    const loss=[0,0];
    for (let turn=0;turn<world.depth;turn++) {
        const queue=[];
        const protectedSlots=new Set();
        for (let side=0;side<2;side++) for (let i=0;i<2;i++) {
            const team=teams[side],user=team.active[i],targets=teams[1-side].active;
            const [roll,accuracy,tie]=world.draws[turn*4+side*2+i];
            const action=turn?best(user,side?world.moves[i]:continuation.get(user.key),targets,-1,amount):
                side?world.response[i]:row.actions[i];
            if (!action) continue;
            if (action.switch) {team.active[i]={...action.switch};continue;}
            if (action.shield) {
                const chain=user.last===board.turn-1?user.chain:0;
                if (accuracy<1/3**chain) protectedSlots.add(i);
                continue;
            }
            const {move,j}=action;
            const s=speed(user,team)*(side?0.88+0.24*tie:1);
            const order=move.priority*10000+(board.effects.has('trickroom')?-s:s)+tie/100;
            queue.push({user,side,move,j,targets,order,roll,accuracy});
        }
        queue.sort((a,b)=>b.order-a.order);
        for (const {user,side,move,j,targets,roll,accuracy} of queue) {
            if (!user.hp || (move.accuracy!==true && move.accuracy<100*accuracy)) continue;
            const aim=targets[j].hp?j:1-j;
            for (let k=0;k<2;k++) {
                if ((!spread(move)&&aim!==k)||(side && protectedSlots.has(k) && !move.breaksProtect)) continue;
                const m=targets[k];
                if (!m.hp) continue;
                const dealt=Math.min(m.hp,amount(user,m,move)*(85+Math.floor(16*roll))/100);
                teams[1-side].hp-=dealt;
                m.hp-=dealt;
                if (!m.hp) {
                    teams[1-side].alive--;
                    if (side&&!turn) loss[k]=1;
                }
            }
        }
        if (teams.some(t=>t.active.some(m=>!m.hp))) break;
    }
    const value=!teams[0].alive?0:!teams[1].alive?1:predict(weights,features(teams));
    return {value,loss};
}

function decide(board,request,msg,data,mode) {
    if (request.active?.length!==2) return null;
    const view=board.view(request);
    if (view.some(t=>t.active.length!==2 || !t.active.every(m=>m?.hp))) return null;
    const bench=request.side.pokemon.map((m,i)=>m.active||m.condition.startsWith('0 ')?null:{...reserve(m),key:i});
    const continuation=new Map();
    const damaging=ids=>ids.map(id=>Dex.moves.get(id)).filter(m=>m.basePower);
    for (const m of bench) if (m) continuation.set(m.key,damaging(m.moves));
    for (let i=0;i<2;i++) {
        const own=request.side.pokemon[i];
        Object.assign(view[0].active[i],{key:i,ability:own.ability,item:own.item});
        continuation.set(i,damaging(request.active[i].moves.filter(m=>!m.disabled).map(m=>m.id)));
    }
    const foe=view[1].active.map((m,i)=>({...m,key:i+6}));
    view[1]={...view[1],active:foe};
    const rules=data.rules;
    const base=parse(msg.command,request,bench,rules);
    if (!base) return null;
    const rows=[{index:-1,actions:base,lp:msg.logp}];
    const used=new Set([msg.command]);
    const limits={attack:6,shield:4,switch:4,support:rules?3:0};
    for (const [index,o] of msg.options.entries()) {
        if (used.has(o.command)) continue;
        const actions=parse(o.command,request,bench,rules);
        if (!actions) continue;
        const kind=actions.some(a=>a.switch)?'switch':actions.some(a=>a.shield)?'shield':actions.some(a=>a.support)?'support':'attack';
        if (!limits[kind] || (mode==='attack' && kind!=='attack') || actions.every(a=>!a.move)) continue;
        if (kind==='attack' && o.logp<msg.options[0].logp-5) continue;
        limits[kind]--;
        used.add(o.command);
        rows.push({index,actions,lp:o.logp,kind});
        if (!Object.values(limits).some(Boolean)) break;
    }
    if (rows.length===1) return null;
    const cache=new Map();
    const amount=(u,t,m)=>{
        const key=u.key+'/'+t.key+'/'+(m.id||m.type);
        if (!cache.has(key)) cache.set(key,hit(board,u,t,m,view[Number(t.key>=6)]));
        return cache.get(key);
    };
    const ctx={view,board,weights:data.weights,amount,continuation,bench,best,hit,speed};
    const p=forward(data.net,inputs(view)).p;
    const pools=foe.map(m=>pool(m,data));
    let seed=board.turn+496;
    const rand=()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296);
    const danger=[0,0],incoming=[0,0];
    const learned=mode!=='defense' && mode!=='attack';
    let n=0;
    for (;n<12;n++) {
        const cls=learned && rand()<0.7?draw(p,rand()):-1;
        const moves=pools.map(sample=>sample(rand()));
        const response=foe.map((m,i)=>best(m,moves[i],view[0].active,cls<0?-1:i?cls%4:Math.floor(cls/4),amount));
        const world={response,moves,draws:Array.from({length:12},()=>[rand(),rand(),rand()]),
            depth:mode==='full' && n>=4?3:2};
        if (rules) rules.prepare(ctx,world,p,n);
        for (const [i,a] of response.entries()) if (a)
            for (let k=0;k<2;k++) if (a.j===k||spread(a.move)) incoming[k]+=amount(foe[i],view[0].active[k],a.move)*0.925;
        for (const row of rows) {
            const {value,loss}=(rules?.simulate??simulate)(ctx,row,world);
            if (row.index===-1) for (let k=0;k<2;k++) danger[k]+=loss[k];
            row.sum=(row.sum??0)+value;
            row.low=Math.min(row.low??1,value);
            row.mean=row.sum/(n+1);
            const risk=mode==='full'?0.15*(row.mean-row.low):0;
            row.rank=row.mean-risk+0.009*Math.max(-4,row.lp-msg.options[0].logp);
        }
        if (n===3) {
            const ranks=rows.map(r=>r.rank).sort((a,b)=>b-a);
            if (ranks[0]-ranks[1]>0.10) {n++;break;}
        }
    }
    const top=rows.reduce((a,b)=>a.rank>=b.rank?a:b);
    const gain=top.rank-rows[0].rank;
    const change=gain>(top.kind==='attack'?0.018:0.045);
    if (data.record) data.record(rows.map(({index,rank,mean})=>({index,rank,mean})));
    return {index:change?top.index:-1,kind:change?top.kind:null,worlds:n,candidates:rows.length,
        ko:danger.map(v=>v/n),incoming:incoming.map(v=>v/n),gain};
}

module.exports={Field,decide,hit,speed,parse,simulate,reserve};
