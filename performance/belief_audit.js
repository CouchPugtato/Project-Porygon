'use strict';

const fs=require('node:fs/promises');
const {isDeepStrictEqual}=require('node:util');
const {models}=require('./search_data');
const {verified}=require('./native');
const {prior}=require('./rollout_world');
const {settings,start}=require('./forecast_player');
const live=require('./live_search');
const {parallel,resources}=require('./scheduler');
const {resume}=require('../tools/entity_scale');
const {digest,publish}=require('../tools/entity_trial');
const {hashFile}=require('../tools/tactical_teacher_smoke');
const {acquireRunLock,inferenceSeed}=require('../tools/counterfactual_rollout');
const {restorePosition,playerObservation}=require('../tools/position_simulator');
const {observeBeliefs}=require('../tools/belief_state');
const {Dex}=require('../external/pokemon-showdown/dist/sim');

const runId=555;
const dir='models/diagnostics/run_0'+runId+'_belief_audit';

function validate(view,world,command) {
    const battle=restorePosition(world.position,{mode:'sample',seed:[9,10,11,12]});
    try {
        const own=battle.getSide(view.side);
        const other=playerObservation(battle,own.foe.id);
        if (!isDeepStrictEqual(playerObservation(battle,view.side),view)) throw Error('unmatched request');
        for (const line of other.log) {
            const [,event,id]=line.split('|');
            if (id?.startsWith(view.side) && ['switch','drag','-damage','-heal','-sethp'].includes(event) &&
                /[0-9]+\/(?!100\b)[0-9]+/.test(line)) throw Error('private health disclosure');
        }
        for (const [i,p] of own.pokemon.entries()) {
            const entry=view.request.side.pokemon[i];
            if (p.getHealth().secret!==entry.condition || !isDeepStrictEqual(p.getSwitchRequestData().stats,entry.stats))
                throw Error('own state mismatch');
        }
        const facts=observeBeliefs(view);
        for (const visible of facts.opponent.pokemon) {
            const p=own.foe.pokemon.find(p=>p.fullname===visible.key);
            if (!p || p.getHealth().shared.split(' ')[0]!==visible.health.display.split(' ')[0] ||
                p.hp && p.status!==visible.status || visible.moves.some(id=>!p.moves.includes(id)))
                throw Error('opponent projection mismatch');
        }
        if (!battle.choose(view.side,command.replace(/^\/choose\s+/,'')) ||
            !battle.choose(own.foe.id,'default')) throw Error('unplayable reconstructed turn');
        if (!battle.ended && battle.turn===view.turn && battle.requestState!=='switch')
            throw Error('reconstructed turn stalled');
    } finally {battle.destroy();}
}

function predictions(view,worlds) {
    return observeBeliefs(view).opponent.pokemon.filter(p=>p.active_slots.length).map(p=>{
        const votes={ability:{},item:{},move:{}};
        for (const w of worlds) {
            const {set}=w.sets.find(entry=>entry.key===p.key);
            const add=(kind,id)=>votes[kind][id]=(votes[kind][id]??0)+w.weight;
            if (!p.ability) add('ability',Dex.toID(set.ability));
            if (!p.item) add('item',Dex.toID(set.item));
            for (const id of set.moves) if (!p.moves.includes(id)) add('move',id);
        }
        const best=kind=>Object.keys(votes[kind]).sort((a,b)=>votes[kind][b]-votes[kind][a])[0];
        return {key:p.key,ability:best('ability'),item:best('item'),move:best('move')};
    });
}

function grade(guesses,truth) {
    const totals={};
    for (const field of ['ability','item','move']) {
        let n=0,hits=0;
        for (const g of guesses) {
            const mon=truth.find(p=>p.ident===g.key);
            if (!mon || g[field]===undefined) continue;
            n++;
            hits+=Number(field==='move'?mon.moves.includes(g.move):mon[field]===g[field]);
        }
        totals[field]={n,hits};
    }
    return totals;
}

function summary(games) {
    const rows=games.flatMap(g=>g.rows);
    const byGroup=group=>{
        const ready=group.filter(r=>r.ready).length;
        return {n:group.length,ready,coverage:ready/Math.max(1,group.length)};
    };
    const all=byGroup(rows),later=byGroup(rows.filter(r=>r.turn>1));
    const reasons={},accuracy={};
    for (const r of rows) if (!r.ready) {
        const reason=r.validated?'low effective sample size':Object.keys(r.reasons).at(-1)??'low effective sample size';
        reasons[reason]=(reasons[reason]??0)+1;
    }
    for (const kind of ['move','ability','item']) {
        const n=games.reduce((s,g)=>s+g.hidden[kind].n,0);
        const hits=games.reduce((s,g)=>s+g.hidden[kind].hits,0);
        accuracy[kind]={n,hits,rate:n?hits/n:null};
    }
    return {games:games.length,all,later,reasons,accuracy,validated:rows.reduce((n,r)=>n+r.validated,0),
        passed:games.length===100 && all.coverage>=0.90 && later.coverage>=0.85};
}

async function signature() {
    return Promise.all([__filename,live.executable,...['./observed_board','./weighted_worlds','./weighted_search',
        './interventions','./preference_search','./preference_features','./preference_model','./strategy_features','./strategy_leaf','./strategy_value','./strategy_samples','./live_search','./live_worlds','./rollout_pair','./expanded_actions','../tools/belief_state',
        '../external/pokemon-showdown/dist/sim/battle'].map(f=>require.resolve(f))].map(hashFile));
}

async function run() {
    await fs.mkdir(dir,{recursive:true});
    const lock=await acquireRunLock(dir);
    try {
        const pool=await prior(),parents=await models(),data=await settings();
        const {model}=await verified('models/diagnostics/run_0511_corrections/model2.json');
        const hashes=await signature();
        const id=digest([runId,hashes,parents,pool.hash,model,data.id]);
        const jobs=await parallel(parents,2,await resources(require('./trial.json')),Date.now()+7200000,async(parent,lane)=>{
            const file=dir+'/lane_'+lane.index+'.json';
            const state=await resume(file,digest([id,lane.index]),{games:[]});
            const count=lane.index?33:34;
            if (state.games.length===count) return state.games;
            const config={approximate:true,rollouts:0,decisionMs:4000,rebuildMs:250,gameMs:30000,width:1};
            const agent=await live.start(parent,data,pool,model,config);
            const opponent=await start(parent,'defense',data);
            // the evaluation side alone retains the initial roster for grading after play
            let truth;
            const player=opponent.player.bind(opponent);
            opponent.player=(...args)=>{
                const actor=player(...args);
                return {...actor,send(msg) {
                    if (msg.type==='request' && !truth) truth=structuredClone(msg.payload.side.pokemon);
                    actor.send(msg);
                }};
            };
            try {
                for (let i=state.games.length;i<count;i++) {
                    await lane.check();
                    truth=null;
                    const rows=[],guesses=[];
                    config.seed=inferenceSeed(58933+runId,i,lane.index);
                    config.audit=(view,worlds,command,record)=>{
                        for (const world of worlds) validate(view,world,command);
                        const ready=worlds.length>=4 && record.update.effective>=3;
                        rows.push({turn:view.turn,ready,validated:worlds.length,reasons:record.update.reasons});
                        if (ready) guesses.push(...predictions(view,worlds));
                    };
                    await agent.game(0,null,'native',runId*1000000+lane.index*100000,2*i+i%2,'historical',opponent);
                    state.games.push({rows,hidden:grade(guesses,truth)});
                    await publish(file,state);
                    if ((i+1)%10===0) console.log('audit',lane.index,i+1,'of',count);
                }
                return state.games;
            } finally {await Promise.all([agent.close(),opponent.close()]);}
        });
        const result=summary(jobs.flat());
        await publish(dir+'/report.json',{id,hashes,result});
        console.log(result);
    } finally {await lock.release();}
}
if (require.main===module) run().catch(e=>{console.error(e.stack.slice(0,950));process.exitCode=1;});
module.exports={validate,predictions,grade,summary,signature,dir};

