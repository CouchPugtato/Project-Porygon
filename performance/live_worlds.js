'use strict';

const {isDeepStrictEqual}=require('node:util');
const {Dex}=require('../external/pokemon-showdown/dist/sim');
const {PRNG}=require('../external/pokemon-showdown/dist/sim/prng');
const {observeBeliefs}=require('../tools/belief_state');
const {constructOpeningWorld,constructReplayOpening}=require('../tools/opening_world');
const {propagateWorld,nextSeed}=require('../tools/planner_beliefs');
const {restorePosition,playerObservation}=require('../tools/position_simulator');
const {digest}=require('../tools/entity_trial');

function proposal(facts,pool,rng) {
    const sets=[],used=new Set();
    for (const mon of facts.opponent.pokemon) {
        const observed=pool.bySpecies.get(mon.species)??[];
        const matches=observed.filter(({set})=>
            mon.moves.every(m=>set.moves.includes(m)) &&
            (!mon.ability || Dex.toID(set.ability)===mon.ability) &&
            (!mon.item?.last_revealed || Dex.toID(set.item)===mon.item.last_revealed) &&
            (!mon.tera_type || Dex.toID(set.teraType)===mon.tera_type));
        if (!observed.length) return null;
        const {base,set}=rng.sample(matches.length?matches:observed);
        // visible evidence first with unknown slots from the historical build
        const moves=[...new Set([...mon.moves,...set.moves])].slice(0,4);
        const ability=mon.ability||set.ability;
        const item=mon.item?.last_revealed||set.item;
        const teraType=mon.tera_type?Dex.types.get(mon.tera_type).name:set.teraType;
        used.add(base);
        sets.push({key:mon.key,set:{...set,moves,ability,item,teraType,level:mon.level,gender:mon.gender}});
    }
    for (let i=0;sets.length<6 && i<64;i++) {
        const {base,set}=rng.sample(pool.pool);
        if (used.has(base)) continue;
        used.add(base);
        sets.push({key:facts.opponent.side+': Reserve '+sets.length,set});
    }
    return sets.length===6?sets:null;
}

function verifiedView(position,view) {
    const battle=restorePosition(position,{mode:'sample',seed:[1,2,3,4]});
    try {return isDeepStrictEqual(playerObservation(battle,view.side),view);}
    finally {battle.destroy();}
}

class LiveWorlds {
    constructor(pool,seed) {
        this.pool=pool;
        this.rng=new PRNG(seed);
        this.history=[];
        this.worlds=[];
    }
    update(view,choice,deadline) {
        const previous=this.history.at(-1)?.view;
        if (previous && (view.side!==previous.side || previous.turn>view.turn ||
            previous.log.some((s,i)=>s!==view.log[i]))) throw Error('nonchronological live evidence');
        if (previous && isDeepStrictEqual(previous,view)) return this.last;
        const facts=observeBeliefs(view);
        this.history.push({view,choice});
        const survivors=new Map();
        const stats={retained:0,rebuilt:0,nodes:0,reasons:{}};
        const budget={diagnostics:stats.reasons,filter_evidence:!facts.issues.length,condition_chance:true,
            available:()=>performance.now()<deadline && stats.nodes<128,consume:()=>stats.nodes++};
        const keep=(position,key)=>{
            if (!position) return;
            if (!verifiedView(position,view)) throw Error('live world failed projection check');
            survivors.set(key,position);
        };
        for (const {position,key} of this.worlds) {
            if (!budget.available()) break;
            keep(propagateWorld(position,previous,choice,view,this.rng,budget,2),key);
        }
        stats.retained=survivors.size;
        // fresh hidden teams constrained by all evidence at this decision
        for (let i=0;i<16 && !facts.issues.length && survivors.size<8 && budget.available();i++) {
            const sets=proposal(facts,this.pool,this.rng);
            if (!sets) {
                stats.reasons.noRoster=1;
                break;
            }
            const key=digest(sets);
            if (survivors.has(key)) continue;
            const options={seed:nextSeed(this.rng),chance_seed:nextSeed(this.rng),attempts:1,proposal_sets:sets};
            const start=this.history[0].view;
            if (previous && view.turn===1 && view.log.length<=start.log.length) break;
            const opening=previous?constructReplayOpening(start,view,options):constructOpeningWorld(view,options);
            if (!opening.supported) {
                const reason=opening.unsupported[0]?.code??Object.keys(opening.rejected)[0]??'opening';
                stats.reasons[reason]=(stats.reasons[reason]??0)+1;
                if (reason==='own_request_not_reconstructable') break;
                continue;
            }
            let position=opening.position;
            for (let j=1;position && j<this.history.length;j++) {
                if (!budget.available()) {position=null;break;}
                const step=this.history[j];
                position=propagateWorld(position,this.history[j-1].view,step.choice,step.view,this.rng,budget,2);
            }
            keep(position,key);
        }
        this.worlds=Array.from(survivors,([key,position])=>({key,position}));
        stats.rebuilt=this.worlds.length-stats.retained;
        if (facts.issues.length) stats.reasons[facts.issues[0].code]=1;
        return this.last=stats;
    }
}
module.exports={LiveWorlds,proposal,verifiedView};

