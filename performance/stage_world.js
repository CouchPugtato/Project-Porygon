'use strict';

const {isDeepStrictEqual}=require('node:util');
const {Battle,Dex}=require('../external/pokemon-showdown/dist/sim');
const {PRNG}=require('../external/pokemon-showdown/dist/sim/prng');
const {capturePosition,playerObservation,FORMAT,pendingSides}=require('../tools/position_simulator');
const {inferenceSeed,seedTuple}=require('../tools/counterfactual_rollout');
const {digest}=require('../tools/entity_trial');
const {describe}=require('./correction_features');

function team(pool,seed,fixed=[]) {
    const used=new Set(fixed.filter(Boolean).map(s=>Dex.species.get(s.species).baseSpecies));
    let index=0;
    return Array.from({length:6},(_,i)=>{
        if (fixed[i]) return fixed[i];
        while (index<128) {
            const {base,set}=pool.pool[inferenceSeed(seed,index++,7)%pool.pool.length];
            if (used.has(base)) continue;
            used.add(base);
            return {...set,name:'Unit '+(i+1)};
        }
        throw Error('insufficient species');
    });
}

function start(teams,seed) {
    return new Battle({formatid:FORMAT,seed:seedTuple(seed,0,5),strictChoices:true,
        p1:{name:'Alpha',team:structuredClone(teams.p1)},p2:{name:'Beta',team:structuredClone(teams.p2)}});
}

function stage(view) {
    if (view.turn===1) return 'opening';
    const lost=view.log.filter(l=>l.startsWith('|faint|')).length;
    if (lost>=6) return 'endgame';
    if (view.turn>=3 && lost>=1) return 'midgame';
    return null;
}

function stakes(options) {
    const speed=['tailwind','trickroom','icywind','electroweb','bulldoze','thunderwave','scaryface'];
    const flags=[];
    if (options.some(o=>o.x[35]>=0.5 || o.x[11]>=0.5)) flags.push('knockout');
    if (options.some(o=>o.actions.some(a=>a.switch||a.shield))) flags.push('defense');
    if (options.some(o=>o.actions.some(a=>speed.includes(a.move?.id)))) flags.push('speed');
    return flags;
}

async function generate(pool,runner,seed,side) {
    const teams={p1:team(pool,inferenceSeed(seed,0,1)),p2:team(pool,inferenceSeed(seed,0,2))};
    const battle=start(teams,seed);
    const initial=capturePosition(battle,'belief-sample');
    battle.destroy();
    const tape=[],candidates=[];
    const observer={
        inspect(view,board,msg,command) {
            const phase=stage(view);
            if (!phase || view.phase!=='move' || command===msg.command) return;
            const input=describe(board,view.request,msg);
            if (!input) return;
            const choice=input.rows.find(r=>r.command===command);
            if (!choice) return;
            const options=[input.rows[0],choice],flags=stakes(options);
            if (!flags.length) return;
            candidates.push({phase,flags,view,commands:options.map(o=>o.command),x:options.map(o=>o.x),
                prefix:tape.slice(),key:digest(view),seed});
        },
        advance(commands) {tape.push(commands);}
    };
    await runner.branch(initial,side,null,seed,observer);
    return {teams,candidates};
}

// only synthetic prefixes and previously observed sets
function hypotheses(row,teams,pool,seed) {
    const foe=row.view.side==='p1'?'p2':'p1';
    const seen=new Map();
    for (const line of row.view.log) {
        const [,kind,ident='',detail]=line.split('|');
        if (!ident.startsWith(foe)) continue;
        const slot=Number(ident.match(/: Unit ([1-6])$/)?.[1])-1;
        if (!Number.isInteger(slot)) continue;
        if (['switch','drag','replace'].includes(kind) && !seen.has(slot)) seen.set(slot,new Set());
        if (kind==='move') seen.get(slot)?.add(Dex.toID(detail));
    }
    const fixed=[];
    for (const [slot,moves] of seen) {
        const ref=teams[foe][slot];
        const alternatives=pool.bySpecies.get(Dex.toID(ref.species))??[];
        const possible=alternatives.filter(({set})=>[...moves].every(m=>set.moves.includes(m)));
        const set=possible[inferenceSeed(seed,slot,4)%possible.length]?.set??ref;
        // preserve observed move slots for the synthetic command tape
        const remaining=set.moves.filter(m=>!moves.has(m));
        const ordered=ref.moves.map(m=>moves.has(m)?m:remaining.shift());
        fixed[slot]={...set,name:ref.name,gender:ref.gender,level:ref.level,moves:ordered};
    }
    return {...teams,[foe]:team(pool,seed,fixed)};
}

function replay(row,teams) {
    const battle=start(teams,row.seed);
    try {
        let last=0;
        for (const commands of row.prefix) {
            if (battle.ended || !isDeepStrictEqual(pendingSides(battle),Object.keys(commands))) return null;
            if (battle.turn!==last) {
                last=battle.turn;
                battle.prng=new PRNG(seedTuple(row.seed,last,12));
            }
            for (const [side,choice] of Object.entries(commands)) {
                if (!battle.choose(side,choice)) return null;
            }
        }
        // exact visible damage and reveals including the current request
        if (!isDeepStrictEqual(playerObservation(battle,row.view.side),row.view)) return null;
        return capturePosition(battle,'belief-sample');
    } catch (error) {
        if (/^\[(Invalid|Unavailable) choice\]/.test(error.message)) return null;
        throw error;
    } finally {battle.destroy();}
}
module.exports={generate,stage,stakes,hypotheses,replay,team};

