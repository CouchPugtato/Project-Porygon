'use strict';

const {Dex}=require('../external/pokemon-showdown/dist/sim');
const {features}=require('./position');
const {predict}=require('./search_value');

function stat(mon,key) {
    const boost=mon.boosts[key]??0;
    return mon.stats[key]*(boost>0?1+boost/2:2/(2-boost));
}

function damage(user,target,move) {
    if (!move.basePower || !Dex.getImmunity(move.type,target.types)) return 0;
    const physical=move.category==='Physical';
    const attack=stat(user,physical?'atk':'spa');
    const defense=stat(target,physical?'def':'spd');
    const stab=user.types.includes(move.type)?1.5:1;
    const spread=['allAdjacentFoes','allAdjacent'].includes(move.target)?0.75:1;
    const burn=physical&&user.status==='brn'?0.5:1;
    const base=(2*user.level/5+2)*move.basePower*attack/defense/50+2;
    return base*stab*burn*spread*2**Dex.getEffectiveness(move.type,target.types)/(target.max||target.stats.hp);
}

function attacks(team,foe,request,cache) {
    return team.active.map((user,i)=>{
        const moves=request?request.active[i]?.moves.filter(m=>!m.disabled).map(m=>m.id)??[]:user.moves;
        const choices=moves.map(id=>Dex.moves.get(id)).filter(m=>m.basePower);
        // generic stab attacks stand in for unrevealed coverage
        if (!request && moves.length<4) for (const type of user.types)
            choices.push({type,category:user.stats.atk>user.stats.spa?'Physical':'Special',
                basePower:80,priority:0,accuracy:100,target:'normal'});
        return choices.map(move=>{
            const key=[i,move.id??move.type,Boolean(request)].join('/');
            if (!cache.has(key)) cache.set(key,foe.active.map(m=>damage(user,m,move)));
            return {move,hits:cache.get(key)};
        });
    });
}

function best(options,targets,roll) {
    const rows=[];
    for (const option of options) for (const [j,m] of targets.entries()) if (m.hp) {
        const hit=option.hits[j];
        rows.push({...option,j,score:Math.min(hit,m.hp)+(hit*0.925>=m.hp?0.45:0)});
    }
    rows.sort((a,b)=>b.score-a.score);
    return rows[roll<0.7?0:Math.min(1,rows.length-1)];
}

function parse(command,request,options) {
    const parts=command.replace(/^\/choose /,'').split(/,\s*/);
    if (parts.length!==2) return null;
    const acts=[];
    for (const [i,part] of parts.entries()) {
        const match=part.match(/^move (\d+)(?: ([12]))?$/);
        if (!match) return null;
        const move=request.active[i]?.moves[Number(match[1])-1];
        const option=options[i].find(row=>row.move.id===move?.id);
        if (!option || (!match[2] && option.move.target!=='allAdjacentFoes')) return null;
        acts.push({...option,j:Number(match[2]??1)-1});
    }
    return acts;
}

function simulate(view,actions,options,world,weights) {
    const teams=view.map(t=>({...t,active:t.active.map(m=>({...m}))}));
    for (let turn=0;turn<2;turn++) {
        const queue=[];
        for (let side=0;side<2;side++) for (let i=0;i<2;i++) {
            const user=teams[side].active[i],targets=teams[1-side].active;
            const [choice,roll,accuracy,tie]=world[turn*4+side*2+i];
            const act=!turn&&!side?actions[i]:best(options[side][i],targets,choice);
            if (!user.hp || !act) continue;
            const speed=stat(user,'spe')*(user.status==='par'?0.5:1)*(side?0.88+0.24*tie:1);
            queue.push({...act,user,targets,side,roll,accuracy,order:act.move.priority*5000+speed+tie*0.001});
        }
        queue.sort((a,b)=>b.order-a.order);
        for (const {user,move,targets,side,j,hits,roll,accuracy} of queue) {
            if (!user.hp || (move.accuracy!==true && move.accuracy<accuracy*100)) continue;
            const spread=['allAdjacentFoes','allAdjacent'].includes(move.target);
            const target=targets[j].hp?j:1-j;
            for (const [k,m] of targets.entries()) if (m.hp && (spread||k===target)) {
                const dealt=Math.min(m.hp,hits[k]*(0.85+0.15*roll));
                m.hp-=dealt;
                teams[1-side].hp-=dealt;
                if (!m.hp) teams[1-side].alive--;
            }
        }
        // stop at a replacement boundary before guessing the next pair
        if (teams.some(t=>t.active.some(m=>!m.hp))) break;
    }
    if (!teams[0].alive) return 0;
    if (!teams[1].alive) return 1;
    return predict(weights,features(teams));
}

function choose(board,request,message,weights) {
    if (!request.active || request.active.length!==2) return null;
    const view=board.view(request);
    if (view.some(t=>t.active.length!==2 || !t.active.every(m=>m?.hp))) return null;
    const cache=new Map();
    const options=[attacks(view[0],view[1],request,cache),attacks(view[1],view[0],null,cache)];
    const base=parse(message.command,request,options[0]);
    if (!base) return null;
    const rows=[{index:-1,acts:base,lp:message.logp}];
    for (const [index,o] of message.options.entries()) {
        if (o.command===message.command || o.logp<message.options[0].logp-4) continue;
        const acts=parse(o.command,request,options[0]);
        if (acts) rows.push({index,acts,lp:o.logp});
    }
    if (rows.length<2) return null;
    // common random draws for every alternative independent of the battle seed
    let seed=97+board.turn;
    const random=()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296);
    for (let n=1;n<=12;n++) {
        const world=Array.from({length:8},()=>Array.from({length:4},random));
        for (const row of rows) {
            const value=simulate(view,row.acts,options,world,weights);
            (row.values??=[]).push(value);
            row.mean=row.values.reduce((a,b)=>a+b,0)/n;
            const variance=row.values.reduce((v,x)=>v+(x-row.mean)**2,0)/n;
            row.rank=row.mean-0.25*Math.sqrt(variance)+0.012*row.lp;
        }
        if (n===4) {
            const ranks=rows.map(r=>r.rank).sort((a,b)=>b-a);
            if (ranks[0]-ranks[1]>0.10) break;
        }
    }
    const winner=rows.reduce((a,b)=>a.rank>=b.rank?a:b);
    const gain=winner.mean-rows[0].mean;
    return {index:gain>0.025 && winner.rank>rows[0].rank+0.015?winner.index:-1,
        gain,worlds:winner.values.length,candidates:rows.length};
}

module.exports={choose,damage,simulate};
