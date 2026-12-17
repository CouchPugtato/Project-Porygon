'use strict';

const {Dex}=require('../external/pokemon-showdown/dist/sim');
const {parse,reserve,speed,hit}=require('./defense');

const spread=m=>m.target==='allAdjacentFoes'||m.target==='allAdjacent';
const cap=x=>Math.min(1,x);
const knockout=(d,hp)=>d?Math.max(0,cap((d-hp)/(0.15*d)+0.05)):0;

// estimate which slot each opponent threatens before considering our switch
function threats(board,own,foe) {
    return foe.active.map(u=>{
        const moves=u.moves.map(id=>Dex.moves.get(id)).filter(m=>m.basePower);
        if (u.moves.length<4) for (const type of u.types)
            moves.push({type,category:u.stats.atk>u.stats.spa?'Physical':'Special',basePower:80,priority:0});
        const options=[];
        for (const move of moves) {
            const hits=own.active.map(t=>hit(board,u,t,move,own));
            const values=hits.map((d,j)=>Math.min(d,own.active[j].hp)+0.5*knockout(d,own.active[j].hp));
            if (spread(move)) options.push({move,hits,value:values[0]+values[1]});
            else for (let j=0;j<2;j++) options.push({move,hits:j?[0,hits[j]]:[hits[j],0],value:values[j]});
        }
        options.sort((a,b)=>b.value-a.value);
        return options[0]??{hits:[0,0],value:0};
    });
}

function choices(request,msg) {
    const bench=request.side.pokemon.map(m=>m.active||m.condition.startsWith('0 ')?null:reserve(m));
    const actions=parse(msg.command,request,bench);
    if (!actions) return [];
    const rows=[{index:-1,actions,lp:msg.logp,command:msg.command}];
    const limits={attack:6,shield:4,switch:4};
    for (const [index,o] of msg.options.entries()) {
        if (o.command===msg.command) continue;
        const actions=parse(o.command,request,bench);
        if (!actions || actions.every(a=>!a.move)) continue;
        const kind=actions.some(a=>a.switch)?'switch':actions.some(a=>a.shield)?'shield':'attack';
        if (!limits[kind] || (kind==='attack' && o.logp<msg.options[0].logp-5)) continue;
        limits[kind]--;
        rows.push({index,actions,lp:o.logp,command:o.command});
        if (!limits.attack&&!limits.shield&&!limits.switch) break;
    }
    return rows;
}

function describe(board,request,msg) {
    if (request.active?.length!==2) return null;
    const [own,foe]=board.view(request);
    if (![own,foe].every(t=>t.active.length===2 && t.active.every(m=>m?.hp))) return null;
    const rows=choices(request,msg);
    if (rows.length<2) return null;
    for (const [i,m] of own.active.entries()) {
        const {ability,item}=request.side.pokemon[i];
        Object.assign(m,{ability,item});
    }
    const attacks=threats(board,own,foe);
    const risk=own.active.map((u,i)=>attacks.reduce((sum,a)=>sum+a.hits[i],0));
    const speeds=[own,foe].map(t=>t.active.map(m=>speed(m,t)*(board.effects.has('trickroom')?-1:1)));
    const incoming=risk.map((v,i)=>knockout(v,own.active[i].hp));
    const top=msg.options[0].logp;
    for (const row of rows) {
        const dealt=[0,0],early=[0,0],taken=[0,0];
        const slots=[];
        let shield=0,swap=0,preserved=0,partner=0;
        for (const [i,a] of row.actions.entries()) {
            const u=own.active[i];
            let before=0,offense=0,fast=0;
            for (let j=0;j<2;j++) {
                const t=foe.active[j],reply=attacks[j];
                const first=(a.move?.priority??0)>(reply.move?.priority??0) ||
                    ((a.move?.priority??0)===(reply.move?.priority??0) && speeds[0][i]>speeds[1][j]);
                fast+=Number(first)/2;
                if (!first) before+=reply.hits[i];
                if (a.move && (a.j===j||spread(a.move))) {
                    const d=hit(board,u,t,a.move,foe)*(a.move.accuracy===true?1:a.move.accuracy/100);
                    dealt[j]+=d;
                    if (first) early[j]+=d;
                    offense+=Math.min(d,t.hp);
                }
                if (reply.hits[i] && a.switch) taken[i]+=hit(board,t,a.switch,reply.move,own);
            }
            if (a.shield) {
                shield++;
                taken[i]=u.last===board.turn-1 && u.chain?risk[i]*(1-1/3**u.chain):0;
            } else if (a.switch) swap++;
            else taken[i]=risk[i];
            const hp=a.switch?.hp??u.hp;
            const saved=incoming[i]-knockout(taken[i],hp);
            preserved+=saved;
            partner+=offense*(1-incoming[1-i]);
            slots.push([u.hp,cap(risk[i]),incoming[i],fast,knockout(before,u.hp),
                cap(taken[i]),knockout(taken[i],hp),saved,offense,offense*(1-knockout(before,u.hp)),
                Number(!!a.shield),Number(!!a.switch),Number(!!a.move && spread(a.move)),hp]);
        }
        const x=[1,Math.max(-1,(row.lp-top)/12),shield,swap,preserved,partner];
        for (let k=0;k<slots[0].length;k++) x.push(slots[0][k]+slots[1][k],Math.max(slots[0][k],slots[1][k]));
        let net=0,kills=0,preempt=0,prevented=0;
        for (let j=0;j<2;j++) {
            const hp=foe.active[j].hp;
            kills+=knockout(dealt[j],hp);
            preempt+=knockout(early[j],hp);
            prevented+=knockout(early[j],hp)*cap(attacks[j].value);
            net+=Math.min(dealt[j],hp)-Math.min(taken[j],row.actions[j].switch?.hp??own.active[j].hp);
        }
        x.push(net,kills,preempt,prevented,net+0.5*(kills+preserved)+prevented,Number(dealt.every(d=>d>0)));
        if (!x.every(Number.isFinite)) throw Error('invalid correction features');
        row.x=x;
    }
    const x=rows[0].x;
    const gate=x.concat(x.map((v,i)=>Math.max(...rows.map(r=>r.x[i]))-v));
    return {rows,gate};
}

module.exports={describe,choices,knockout};
