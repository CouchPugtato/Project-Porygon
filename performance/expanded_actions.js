'use strict';

const {Dex}=require('../external/pokemon-showdown/dist/sim');
const {expandedMoveActions}=require('../tools/opening_actions');
const {digest}=require('../tools/entity_trial');
const {describe}=require('./correction_features');
const {select}=require('./correction_model');
const {reserve,parse,Field}=require('./defense');
const forecast=require('./forecast');
const {generate}=require('./stage_world');

const speedMoves=new Set(['tailwind','icywind','electroweb','scaryface','thunderwave','trickroom','bulldoze']);
const support=new Set([...forecast.support,...speedMoves]);
const spread=m=>['allAdjacent','allAdjacentFoes'].includes(m.target);
const canonical=command=>command.replace(/^\/choose /,'').replace(/ terastallize (-?\d)/g,' $1 terastallize');

function rankDamage(dealt,targets) {
    return targets.reduce((n,t,j)=>n+Math.min(t.hp,dealt[j])+0.45*Number(dealt[j]>=t.hp),0);
}

function best(user,moves,targets,aim,amount) {
    let score=-1,choice=null;
    for (const move of moves??[]) for (let j=0;j<(spread(move)?1:2);j++) {
        const hits=targets.map((t,i)=>i===j||spread(move)?amount(user,t,move):0);
        const value=rankDamage(hits,targets)+Number(aim===j)*0.35;
        if (value>score) {
            score=value;
            choice={move,j};
        }
    }
    return choice;
}

function context(view,data) {
    const board=new Field();
    for (const line of view.log) if (line) board.event(line);
    const {request}=view;
    const [own,foe]=board.view(request);
    const continuation=new Map();
    const bench=request.side.pokemon.map((p,i)=>p.active||p.condition.startsWith('0 ')?null:{...reserve(p),key:i});
    const damaging=ids=>ids.map(id=>Dex.moves.get(id)).filter(m=>m.basePower);
    for (const m of bench) if (m) continuation.set(m.key,damaging(m.moves));
    for (let i=0;i<2;i++) {
        const p=request.side.pokemon[i];
        Object.assign(own.active[i],{key:i,item:p.item,ability:p.ability});
        continuation.set(i,damaging(request.active[i].moves.filter(m=>!m.disabled).map(m=>m.id)));
        foe.active[i].key=6+i;
    }
    const amount=(u,t,m)=>forecast.estimate(board,u,t,m,t.key>=6?foe:own);
    const enemies=foe.active.map(m=>{
        const possible=m.types.flatMap(t=>Object.entries(data.moves[t]??{})).sort((a,b)=>b[1]-a[1]);
        return damaging([...new Set([...m.moves,...possible.map(([id])=>id)])].slice(0,4));
    });
    return {board,view:[own,foe],weights:data.weights,amount,best,continuation,bench,enemies};
}

function option(ctx,request,o) {
    const command=canonical(o.command);
    const actions=parse(command.replaceAll(' terastallize',''),request,ctx.bench,{support});
    if (!actions) return null;
    const tera=command.split(',').findIndex(c=>c.includes('terastallize'));
    const [own,foe]=ctx.view;
    const hits=[0,0];
    let switches=0,protect=0,speed=0,assist=0;
    for (const [i,a] of actions.entries()) {
        if (a.switch) switches++;
        if (a.shield) protect++;
        if (a.support) assist++;
        if (!a.move) continue;
        if (speedMoves.has(a.move.id)) speed++;
        for (const [j,target] of foe.active.entries()) {
            if (!spread(a.move) && a.j!==j) continue;
            const boost=tera===i && request.active[i].canTerastallize===a.move.type?
                (own.active[i].types.includes(a.move.type)?4/3:1.5):1;
            hits[j]+=ctx.amount(own.active[i],target,a.move)*boost*(a.move.accuracy===true?1:a.move.accuracy/100);
        }
    }
    const focus=actions.every(a=>a.move?.basePower && !spread(a.move)) && actions[0].j===actions[1].j;
    const kind=speed?'speed':switches?'switch':protect?'protect':assist?'assist':focus?'focus':'attack';
    const damage=rankDamage(hits,foe.active);
    const quick=damage+0.22*protect+0.2*speed+0.15*assist+0.04*o.logp-0.08*Number(tera>=0);
    const x=[1,o.logp/10,switches,protect,speed,assist,Number(focus),Number(tera>=0),damage,...hits,
        ...ctx.view.flatMap(t=>[t.hp/6,t.alive/6,...t.active.map(m=>m.hp)])];
    return {command:o.command,actions,tera,kind,quick,logp:o.logp,x};
}

function forecastScore(ctx,request,row) {
    const [own,foe]=ctx.view;
    const active=own.active.map((m,i)=>i===row.tera?{...m,types:[request.active[i].canTerastallize]}:m);
    const scoped={...ctx,view:[{...own,active},foe]};
    let total=0;
    // paired focus and split responses with a second turn of follow up attacks
    for (let n=0;n<4;n++) {
        const response=foe.active.map((m,i)=>best(m,ctx.enemies[i],active,(n>>i)&1,ctx.amount));
        const draws=Array.from({length:8},(_,i)=>[((i*3+n*7)%16)/16,((i+3*n)%13)/13,0.25+0.15*n]);
        total+=forecast.simulate(scoped,row,{response,moves:ctx.enemies,depth:2,draws}).value;
    }
    return total/4+0.015*row.quick;
}

function screen(view,msg,commands,data,model,prepare) {
    let legal;
    try {legal=new Set(expandedMoveActions(view).turns.map(t=>t.command));}
    catch (e) {
        if (/ordinary action generation requires|move action space outside/.test(e.message)) return null;
        throw e;
    }
    const ctx=context(view,data);
    const base=describe(ctx.board,view.request,msg);
    if (!base) return null;
    const residual=base.rows[select(model,base.rows.map(r=>r.x),base.gate,true)].command;
    const options=new Map();
    for (const o of [msg,...msg.options]) {
        if (!legal.has(canonical(o.command)) || options.has(o.command)) continue;
        const row=option(ctx,view.request,o);
        if (row && Number.isFinite(row.quick)) options.set(o.command,row);
    }
    if (commands.some(c=>!options.has(c)) || options.size<4) return null;
    const ranked=[...options.values()].sort((a,b)=>b.quick-a.quick);
    const picks=new Set(commands.map(c=>options.get(c)));
    const add=r=>{if (r && picks.size<16) picks.add(r);};
    add(options.get(residual));
    for (const o of msg.options.slice(0,3)) add(options.get(o.command));
    for (const kind of ['focus','speed','protect','switch','attack','assist'])
        add(ranked.find(r=>r.kind===kind && r.tera<0));
    for (const i of [0,1]) add(ranked.find(r=>r.tera===i));
    for (const r of ranked) add(r);
    for (const row of picks) {
        row.score=forecastScore(ctx,view.request,row);
        if (!Number.isFinite(row.score)) throw Error('invalid tactical estimate');
        row.x.push(row.score);
    }
    const chosen=[...new Set(commands)].map(c=>options.get(c));
    const finish=prepare?.(ranked,picks,row=>forecastScore(ctx,view.request,row));
    const diverse=r=>r.score-0.018*chosen.filter(c=>c.kind===r.kind).length-
        0.04*Number(chosen.some(c=>canonical(c.command).replaceAll(' terastallize','')===canonical(r.command).replaceAll(' terastallize','')));
    while (chosen.length<Math.min(5,picks.size)) {
        chosen.push([...picks].filter(r=>!chosen.includes(r)).sort((a,b)=>diverse(b)-diverse(a))[0]);
    }
    const proposal=finish?.(chosen);
    return {...(proposal?{proposal}:{}),legal:legal.size,screened:picks.size,residual,commands:chosen.map(r=>r.command),
        kinds:chosen.map(r=>r.kind),x:chosen.map(r=>r.x),scores:chosen.map(r=>r.score)};
}

async function source(pool,runner,seed,side,phase,model) {
    const records=new Map();
    const capture={branch:(position,id,command,n,observer)=>runner.branch(position,id,command,n,{
        ...observer,inspect(view,board,msg,chosen) {
            if (chosen!==msg.command) records.set(digest(view),msg);
            observer.inspect(view,board,msg,chosen);
        }
    })};
    const game=await generate(pool,capture,seed,side);
    const rows=game.candidates.filter(c=>c.phase===phase).sort((a,b)=>b.flags.length-a.flags.length||a.key.localeCompare(b.key));
    for (const row of rows) {
        const choices=screen(row.view,records.get(row.key),row.commands,runner.data,model);
        if (choices) return {teams:game.teams,row:{...row,...choices}};
    }
    return null;
}
module.exports={canonical,rankDamage,screen,source};

