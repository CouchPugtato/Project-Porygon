'use strict';

const {Dex}=require('../external/pokemon-showdown/dist/sim');
const {PRNG}=require('../external/pokemon-showdown/dist/sim/prng');
const {observeBeliefs,sampleRevealedSets}=require('../tools/belief_state');
const {validateHypotheticalSet,validateHypotheticalTeam}=require('../tools/hypothesis_legality');
const {nextSeed}=require('../tools/planner_beliefs');
const {restorePosition}=require('../tools/position_simulator');
const {digest}=require('../tools/entity_trial');
const {proposal}=require('./live_worlds');
const {construct,evidence,Unsupported,publicChanges}=require('./observed_board');
const {damage}=require('./turn_search');

function consistent(set,mon) {
    return Dex.toID(set.species)===mon.species && set.level===mon.level &&
        mon.moves.every(id=>set.moves.includes(id)) && (!mon.ability||mon.ability===Dex.toID(set.ability)) &&
        (!mon.item?.last_revealed||mon.item.last_revealed===Dex.toID(set.item)) &&
        (!mon.tera_type||mon.tera_type===Dex.toID(set.teraType));
}

function complete(facts,pool,rng) {
    const missing=facts.opponent.pokemon.filter(m=>!pool.bySpecies.has(m.species));
    if (!missing.length) return proposal(facts,pool,rng);
    const known={...facts,opponent:{...facts.opponent,pokemon:missing}};
    const result=sampleRevealedSets(known,{seed:nextSeed(rng),samples:1,attempts_per_set:16});
    if (!result.particles.length) return null;
    const bySpecies=new Map(pool.bySpecies);
    for (const {set} of result.particles[0].sets) {
        const species=Dex.species.get(set.species);
        bySpecies.set(species.id,[{base:species.baseSpecies,set}]);
    }
    return proposal(facts,{...pool,bySpecies},rng);
}

function weight(position,info,cache) {
    if (!info.damage.length) return 1;
    const battle=restorePosition(position,{mode:'sample',seed:[1,2,3,4]});
    try {
        const roster=new Map(battle.sides.flatMap(side=>side.pokemon.map(p=>[p.fullname,{
            level:p.level,types:p.species.types,stats:p.storedStats,max:p.maxhp,boosts:{},status:''}])));
        let loss=0,count=0;
        for (const hit of info.damage) {
            const move=Dex.moves.get(hit.id),u=roster.get(hit.name),t=roster.get(hit.target);
            if (!u || !t || !move.basePower || move.multihit) continue;
            const key=digest([u,t,hit.id]);
            if (!cache.has(key)) cache.set(key,damage(u,t,move)*0.925);
            const predicted=cache.get(key);
            if (!predicted) continue;
            // broad residuals for unobserved items and previous field conditions
            const error=(predicted-hit.fraction)/(0.09+0.32*predicted);
            loss+=Math.min(4,error*error);
            count++;
        }
        return Math.exp(-0.5*loss/Math.sqrt(Math.max(1,count)));
    } finally {battle.destroy();}
}

class WeightedWorlds {
    constructor(pool,seed) {
        this.pool=pool;
        this.rng=new PRNG(seed);
        this.worlds=[];
        this.damage=new Map();
        this.legal=new Map();
    }
    valid(sets,facts) {
        if (!sets || sets.length!==6) return false;
        const known=new Map(facts.opponent.pokemon.map(m=>[m.key,m]));
        for (const {key,set} of sets) {
            const m=known.get(key);
            if (m && !consistent(set,m)) return false;
            known.delete(key);
            const hash=digest(set);
            if (!this.legal.has(hash)) this.legal.set(hash,!validateHypotheticalSet(structuredClone(set)));
            if (!this.legal.get(hash)) return false;
        }
        return !known.size && !validateHypotheticalTeam(sets.map(r=>r.set));
    }
    update(view,deadline) {
        const changes=this.pool.rebuild?publicChanges(view):null;
        const observed=changes?{...view,log:changes.log}:view;
        const facts=observeBeliefs(observed);
        if (changes) for (const mon of facts.opponent.pokemon) {
            if (changes.traced.has(mon.key)) mon.ability='trace';
        }
        const identity=changes?digest(view):facts.information_sha256;
        if (this.last===identity) return this.stats;
        this.last=identity;
        const old=this.worlds;
        this.worlds=[];
        const stats=this.stats={retained:0,generated:0,attempts:0,missing:0,reasons:{},effective:0};
        const reject=reason=>stats.reasons[reason]=(stats.reasons[reason]??0)+1;
        if (facts.issues.length) {
            reject(facts.issues[0].code);
            return stats;
        }
        stats.missing=facts.opponent.pokemon.filter(m=>!this.pool.bySpecies.has(m.species)).length;
        const seen=new Set();
        try {
            const info=evidence(observed);
            info.changes=changes;
            const retained=old.slice().sort((a,b)=>b.weight-a.weight).slice(0,4);
            for (let i=0;i<32 && this.worlds.length<8 && performance.now()<deadline;i++) {
                stats.attempts++;
                const sets=retained[i]?.sets??complete(facts,this.pool,this.rng);
                if (!this.valid(sets,facts)) {reject('inconsistent roster');continue;}
                const key=digest(sets);
                if (seen.has(key)) {reject('duplicate');continue;}
                seen.add(key);
                let position;
                try {position=construct(view,facts,info,sets,this.rng);}
                catch (e) {
                    if (!(e instanceof Unsupported) || e.message!=='hp outside displayed interval') throw e;
                    reject(e.message);
                    continue;
                }
                const score=weight(position,info,this.damage);
                if (!Number.isFinite(score) || score<=0) throw Error('invalid belief weight');
                this.worlds.push({key,position,sets,weight:score});
                if (retained[i]) stats.retained++;
                else stats.generated++;
            }
        } catch (e) {
            if (!(e instanceof Unsupported)) throw e;
            this.worlds=[];
            reject(e.message);
        }
        const total=this.worlds.reduce((n,w)=>n+w.weight,0);
        if (total) {
            this.rng.shuffle(this.worlds);
            for (const world of this.worlds) world.weight/=total;
            stats.effective=1/this.worlds.reduce((n,w)=>n+w.weight*w.weight,0);
        }
        return stats;
    }
}
module.exports={WeightedWorlds,weight,complete,consistent};

