'use strict';

const {Dex}=require('../external/pokemon-showdown/dist/sim');
const {describe,knockout}=require('./correction_features');
const {speed,hit}=require('./defense');

const cap=n=>Math.min(1,n);
const spread=m=>m.target==='allAdjacentFoes'||m.target==='allAdjacent';
const round=n=>Math.round(n*1000)/1000;

function moves(mon) {
    const known=mon.moves.map(name=>Dex.moves.get(name)).filter(m=>m.basePower);
    if (mon.moves.length<4) for (const type of mon.types)
        known.push({type,basePower:80,category:mon.stats.atk>mon.stats.spa?'Physical':'Special',priority:0});
    return known;
}

function pool(token) {
    const bins=Array(8).fill(0);
    for (let j=0;j<token.length;j++) bins[j%8]+=token[j];
    return bins.map(x=>round(Math.tanh(x/8)));
}

function relations(board,request,msg) {
    const input=describe(board,request,msg);
    if (!input) return null;
    const [own,foe]=board.view(request);
    const tokens=msg.layers.at(-1).map(pool);
    const order=board.effects.has('trickroom')?-1:1;
    const threats=foe.active.map(m=>moves(m));
    const attacks=own.active.map((m,i)=>{
        const {item,ability}=request.side.pokemon[i];
        Object.assign(m,{item,ability});
        return request.active[i].moves.filter(a=>!a.disabled).map(a=>Dex.moves.get(a.id)).filter(a=>a.basePower);
    });
    const matrix=foe.active.map((m,j)=>own.active.map(u=>{
        let d=0,move=null;
        for (const a of threats[j]) {
            const h=hit(board,m,u,a,own);
            if (h>d) {move=a;d=h;}
        }
        return {move,d};
    }));
    const faster=(u,t)=>Number(order*(speed(u,own)-speed(t,foe))>0);
    const danger=own.active.map((u,i)=>matrix.reduce((v,r)=>v+r[i].d,0));
    const risk=own.active.map((u,i)=>knockout(danger[i],u.hp));
    const probes=[Number(danger[0]>=0.5),Number(risk[0]>=0.5),faster(own.active[0],foe.active[0]),
        Number(attacks[0].some(a=>Dex.getEffectiveness(a.type,foe.active[0].types)>0))];
    const candidates=input.rows.map(row=>{
        const edges=[];
        for (const [i,a] of row.actions.entries()) {
            const u=own.active[i],partner=own.active[1-i];
            const shield=Number(!!a.shield),swap=Number(!!a.switch);
            edges.push([1,1,0,shield,swap,u.hp,partner.hp,risk[i],risk[1-i],cap(danger[1-i]),
                Number(!!row.actions[1-i].shield),Number(!!row.actions[1-i].switch),0,0,0,0,0,0,
                ...tokens[i],...tokens[1-i]].map(round));
            for (const [j,t] of foe.active.entries()) {
                const reply=matrix[j][i];
                const aimed=!!a.move && (a.j===j||spread(a.move));
                const out=aimed?hit(board,u,t,a.move,foe):0;
                const taken=a.shield?0:a.switch&&reply.move?hit(board,t,a.switch,reply.move,own):reply.d;
                const priority=(a.move?.priority??0)-(reply.move?.priority??0);
                const first=priority?Number(priority>0):faster(u,t);
                const doubleTarget=Number(aimed && row.actions[1-i].move &&
                    (row.actions[1-i].j===j||spread(row.actions[1-i].move))||false);
                edges.push([1,0,Number(aimed),shield,swap,u.hp,t.hp,risk[i],risk[1-i],cap(reply.d),
                    cap(taken),knockout(taken,a.switch?.hp??u.hp),first,cap(out*0.85),cap(out),
                    knockout(out,t.hp),doubleTarget,cap(matrix[j][1-i].d),...tokens[i],...tokens[j+2]].map(round));
            }
        }
        return {edges,x:row.x.map(round),index:row.index,command:row.command,
            kind:row.actions.some(a=>a.switch)?'switch':row.actions.some(a=>a.shield)?'protect':'attack'};
    });
    return {candidates,gate:input.gate.map(round),probes};
}

module.exports={relations};
