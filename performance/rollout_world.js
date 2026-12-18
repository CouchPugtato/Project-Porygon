'use strict';

const {Dex}=require('../external/pokemon-showdown/dist/sim');
const {TeamValidator}=require('../external/pokemon-showdown/dist/sim/team-validator');
const {constructOpeningWorld,recoverOwnSet}=require('../tools/opening_world');
const {observeBeliefs}=require('../tools/belief_state');
const {FORMAT}=require('../tools/position_simulator');
const {inferenceSeed,seedTuple}=require('../tools/counterfactual_rollout');
const {verified}=require('./native');
const {root}=require('./search_data');
const {dir}=require('./soft_examples');
const {select}=require('./correction_model');
const {digest}=require('../tools/entity_trial');

function opening(text) {
    const log=[];
    for (const line of text.trim().split('\n')) {
        const event=JSON.parse(line);
        if (event.type==='event') log.push(event.line.startsWith('|t:|')?'|t:|':event.line);
        if (event.type==='request') {
            const request=event.payload;
            return {side:request.side.id,turn:1,phase:'move',ended:false,winner:null,request,log};
        }
    }
    throw Error('missing opening request');
}

async function prior() {
    const validator=new TeamValidator(FORMAT);
    const pool=[],bySpecies=new Map();
    for (let lane=0;lane<3;lane++) for (let block=0;block<8;block++) {
        const data=await verified(root+'/'+(491000000+lane*100000+block*1000)+'.json');
        for (const game of data.games) {
            // mirrored seats contain the same team
            if (game.index%2) continue;
            const request=game.trace.find(r=>r.active);
            for (const mon of request.side.pokemon) {
                const set=recoverOwnSet(mon,validator);
                if (!set) continue;
                const species=Dex.species.get(set.species);
                const entry={base:species.baseSpecies,set};
                pool.push(entry);
                if (!bySpecies.has(species.id)) bySpecies.set(species.id,[]);
                bySpecies.get(species.id).push(entry);
            }
        }
    }
    return {pool,bySpecies,hash:digest(pool)};
}

function proposals(view,prior) {
    const beliefs=observeBeliefs(view);
    if (beliefs.issues.length) return null;
    const leads=beliefs.opponent.pokemon.map(mon=>{
        const matches=(prior.bySpecies.get(mon.species)??[]).filter(({set})=>
            (!mon.ability||Dex.toID(set.ability)===mon.ability) && (!mon.item?.current||Dex.toID(set.item)===mon.item.current));
        return {mon,matches};
    });
    if (leads.length!==2 || leads.some(l=>!l.matches.length)) return null;
    return {leads,side:beliefs.opponent.side};
}

function sample(view,prior,seed) {
    const proposal=proposals(view,prior);
    if (!proposal) return {reason:'missing observed lead'};
    const pick=(a,i)=>a[inferenceSeed(seed,i,8)%a.length];
    const used=new Set();
    const sets=proposal.leads.map(({mon,matches},i)=>{
        const {set,base}=pick(matches,i);
        used.add(base);
        return {key:mon.key,set:{...set,level:mon.level,gender:mon.gender}};
    });
    for (let i=2;i<64 && sets.length<6;i++) {
        const {set,base}=pick(prior.pool,i);
        if (used.has(base)) continue;
        used.add(base);
        sets.push({key:proposal.side+': Unrevealed '+(sets.length-1),set});
    }
    if (sets.length!==6) return {reason:'reserve shortage'};
    const tuple=lane=>seedTuple(seed,0,lane).split(',').map(Number);
    const world=constructOpeningWorld(view,{seed:tuple(1),chance_seed:tuple(2),attempts:1,proposal_sets:sets});
    if (!world.supported) return {reason:Object.keys(world.rejected)[0]??world.unsupported[0].code};
    return {position:world.position,roster:digest(sets)};
}

async function positions(prior) {
    const {model}=await verified('models/diagnostics/run_0511_corrections/model2.json');
    const rows=[],counts={total:0,disagreements:0,covered:0};
    const seen=new Set();
    for (let block=1;block<=10;block++) for (let lane=0;lane<3;lane++) {
        const shard=await verified(dir+'/block_'+block+'_'+lane+'.json');
        const saved=await verified('models/diagnostics/run_0511_corrections/block_'+block+'_'+lane+'.json');
        for (const game of shard.games) {
            counts.total++;
            const label=game.labels[0];
            if (!label.changed) continue;
            counts.disagreements++;
            const view=opening(game.text);
            if (!proposals(view,prior)) continue;
            counts.covered++;
            const key=digest(view);
            if (seen.has(key)) continue;
            seen.add(key);
            const record=game.text.trim().split('\n').map(JSON.parse).find(r=>r.type==='decision_accepted');
            const offset=shard.games.slice(0,shard.games.indexOf(game)).reduce((n,g)=>n+g.labels.filter(l=>l.candidates.length).length,0);
            const input=saved.rows[offset];
            if (input.turn!==1 || label.candidates[input.y].command!==record.command ||
                input.scores.some((v,i)=>v!==label.candidates[i].rank)) throw Error('unaligned opening');
            const correction=select(model,input.x,input.gate,true);
            const commands=[label.original,record.command,label.candidates[correction].command];
            const margin=input.scores[input.y]-input.scores[0];
            rows.push({block,key,view,lane,commands,margin,features:input.x,preferred:input.y,
                residual:correction,reference:game.outcome});
        }
    }
    return {counts,rows:rows.sort((a,b)=>a.key.localeCompare(b.key))};
}

module.exports={opening,prior,proposals,sample,positions};
