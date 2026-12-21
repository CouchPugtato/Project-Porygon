'use strict';

const {Dex}=require('../external/pokemon-showdown/dist/sim');
const {StrategyBoard,threats}=require('./strategy_features');
const {canonical}=require('./expanded_actions');
const {reserve,speed}=require('./defense');
const {estimate}=require('./forecast');

const guards=new Set(['protect','detect','spikyshield','banefulbunker','burningbulwark','silktrap','kingsshield']);
const cap=x=>Math.min(1,Math.max(0,x));
const sum=xs=>xs.reduce((a,b)=>a+b,0);

function encoder(view) {
    const board=new StrategyBoard();
    for (const line of view.log) board.event(line);
    const {request}=view;
    const [us,them]=board.view(request);
    const active=us.active.map((m,i)=>({...m,item:request.side.pokemon[i].item,ability:request.side.pokemon[i].ability}));
    const incoming=threats(board,them.active,active,them,us,true);
    return function encode(command,forecast) {
        const parts=canonical(command).split(/,\s*/);
        if (parts.length!==2 || active.length!==2 || them.active.length!==2) throw Error('expected two active slots');
        const damage=[0,0],early=[0,0],slots=[];
        const order=board.effects.has('trickroom')?-1:1;
        for (const [i,part] of parts.entries()) {
            const tera=part.includes(' terastallize');
            const [kind,n,aim]=part.replace(' terastallize','').split(' ');
            const actor=active[i];
            const swap=kind==='switch';
            const move=swap?null:Dex.moves.get(request.active[i].moves[Number(n)-1]?.id);
            if (!swap && (kind!=='move' || !move?.exists)) throw Error('unknown action');
            const guard=guards.has(move?.id);
            const target=Number(aim)-1;
            const spread=move?.target==='allAdjacentFoes'||move?.target==='allAdjacent';
            const next=swap?reserve(request.side.pokemon[Number(n)-1]):tera?{...actor,types:[request.side.pokemon[i].teraType]}:actor;
            const before=incoming.map(r=>r[i]);
            const after=next===actor?before:threats(board,them.active,[next],them,us,true).map(r=>r[0]);
            const risk=sum(before.map(r=>r.best));
            const taken=guard?0:sum(after.map(r=>r.best));
            const power=move?.basePower??0;
            let offense=0,fast=0,exposed=0,ally=0;
            for (const [j,foe] of them.active.entries()) {
                const first=(move?.priority??0)>0 || !move?.priority && order*(speed(actor,us)-speed(foe,them))>0;
                if (!first) exposed+=before[j].best;
                if (!power || !spread && target!==j) continue;
                const bonus=tera && next.types.includes(move.type)?actor.types.includes(move.type)?4/3:1.5:1;
                const accuracy=typeof move.accuracy==='number'?move.accuracy/100:1;
                const amount=estimate(board,actor,foe,move,them)*bonus*accuracy*0.925;
                damage[j]+=amount;
                offense+=Math.min(foe.hp,amount);
                if (first) {
                    early[j]+=amount;
                    fast+=Math.min(foe.hp,amount);
                }
            }
            if (move?.target==='allAdjacent') ally=cap(estimate(board,actor,active[1-i],move,us));
            const survival=Number(risk>=actor.hp)-Number(taken>=next.hp);
            slots.push([Number(swap),Number(guard),Number(tera),Number(spread),Number((move?.priority??0)>0),
                Number(!swap&&!power&&!guard),actor.hp,next.hp,cap(risk),cap(taken),survival,cap(exposed),
                offense,fast,offense*Number(exposed<actor.hp),ally,Number(!spread&&target===0),Number(!spread&&target===1),
                Number(guard&&actor.last===board.turn-1&&actor.chain>0),Number(tera)*survival]);
        }
        // both partners use the same weights regardless of display order
        const x=[...forecast.slice(1,9),forecast.at(-1)];
        for (let k=0;k<slots[0].length;k++) x.push(slots[0][k]+slots[1][k],Math.abs(slots[0][k]-slots[1][k]));
        for (const amounts of [damage,early]) {
            const perTarget=them.active.map((m,j)=>[Math.min(m.hp,amounts[j]),Number(amounts[j]>=m.hp),
                cap(amounts[j]-m.hp),Number(amounts[j]>=m.hp)*cap(m.stats.spe/300)]);
            for (let k=0;k<4;k++) x.push(perTarget[0][k]+perTarget[1][k]);
        }
        x.push(us.alive/6,them.alive/6,Number(board.effects.has('trickroom')),us.tera,them.tera);
        if (!x.every(Number.isFinite)) throw Error('invalid action encoding');
        return x;
    };
}

function actionInput(view,command,forecast) {
    return encoder(view)(command,forecast);
}

module.exports={actionInput,encoder};

