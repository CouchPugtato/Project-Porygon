'use strict';

const {verified}=require('./native');
const {root,protocol}=require('./decision_audit');
const {freeze}=require('./matched_scale');
const {inputs}=require('./curve_live');
const {start}=require('./live_search');
const {WeightedWorlds}=require('./weighted_worlds');
const {canonical}=require('./expanded_actions');
const {restorePosition,playerObservation}=require('../tools/position_simulator');
const {seedTuple,inferenceSeed,acquireRunLock}=require('../tools/counterfactual_rollout');
const {observeBeliefs}=require('../tools/belief_state');
const {digest}=require('../tools/entity_trial');
const {resources,parallel}=require('./scheduler');
const {estimate}=require('./rollout_report');
const fs=require('node:fs/promises');
const os=require('node:os');
const {toID}=require('../external/pokemon-showdown/dist/sim');

function semantic(request,command) {
    return canonical(command).split(/,\s*/).map((part,i)=>{
        const [kind,slot,target]=part.split(' ');
        if (kind==='pass') return 'pass';
        if (kind==='switch') return 'switch '+toID(request.side.pokemon[slot-1].details.split(',')[0]);
        const id=request.active[i]?.moves[slot-1]?.id;
        if (!id) throw Error('missing move in response');
        return [id,Number(target)||0,Number(part.includes('terastallize'))].join(' ');
    }).join(',');
}

function predict(pool,view,seed,reference) {
    const opponent=view.side==='p1'?'p2':'p1';
    const guesses=[];
    for (const [k,block] of reference.tests.entries()) {
        const worlds=new WeightedWorlds(pool,seedTuple(seed,k+2,8));
        worlds.update(view,performance.now()+2000);
        for (const [j,w] of worlds.worlds.entries()) {
            const trial=block.rows[j];
            if (w.key!==trial.world) throw Error('different sampled roster');
            const battle=restorePosition(w.position,{mode:'sample',seed:[1,2,3,4]});
            try {
                const request=playerObservation(battle,opponent).request;
                guesses.push({command:semantic(request,trial.reply),weight:trial.weight/2,request});
            } finally {battle.destroy();}
        }
    }
    if (guesses.length!==16) throw Error('incomplete forecast');
    return guesses;
}

// private requests only for scoring after all predictions are fixed
async function observe(ctx,row,check) {
    const {lane,mode,i,seed,view}=row;
    const parent=ctx.parents[lane];
    const config={...ctx.config,seed:inferenceSeed(seed,0,5),check};
    const bot=await start(parent,ctx.data,ctx.pool,ctx.model,config);
    let other,matching=false,truth;
    try {
        config.inspect=(v,r)=>{
            if (r.index===row.record.index) matching=digest(v)===digest(view)&&r.detail.played===row.record.detail.played;
        };
        other=mode==='champion'?await start(parent,ctx.data,ctx.pool,ctx.model,{...config,inspect:null,seed:seed+1}):
            await require('./forecast_player').start(parent,mode,ctx.data);
        const player=other.player.bind(other);
        other.player=(...args)=>{
            const actor=player(...args);
            let turn=0,request;
            return {...actor,send(message) {
                if (message.type==='event'&&message.line.startsWith('|turn|')) turn=Number(message.line.slice(6));
                if (message.type==='request') request=message.payload;
                if (turn===view.turn&&message.type==='decision_accepted'&&request?.active) {
                    truth={request,command:semantic(request,message.command)};
                }
                actor.send(message);
            }};
        };
        await bot.game(0,null,'native',seed,i%2,'historical',other);
        return matching?truth:null;
    } finally {await Promise.all([bot.close(),other?.close()]);}
}

function score(guesses,truth,facts) {
    const p=fn=>guesses.reduce((n,g)=>n+g.weight*Number(fn(g)),0);
    const distribution=new Map();
    for (const g of guesses) distribution.set(g.command,(distribution.get(g.command)??0)+g.weight);
    const ranking=[...distribution].sort((a,b)=>b[1]-a[1]).map(r=>r[0]);
    const accuracy={};
    for (const k of [1,3,5]) accuracy['top'+k]=Number(ranking.slice(0,k).includes(truth.command));
    const prob=distribution.get(truth.command)??0;
    const metrics={...accuracy,unseen:Number(!prob),cappedNll:-Math.log(Math.max(1e-6,prob)),
        brier:1-2*prob+[...distribution.values()].reduce((n,x)=>n+x*x,0)};
    const checks={switch:/\bswitch /,protect:/\b(protect|detect|spikyshield|kingsshield|burningbulwark|banefulbunker) /,
        tera:/ 1(,|$)/,focus:/^[a-z]+ ([12]) \d,[a-z]+ \1 \d$/};
    for (const [key,pattern] of Object.entries(checks)) {
        const forecast=p(g=>pattern.test(g.command));
        metrics[key+'Brier']=(forecast-Number(pattern.test(truth.command)))**2;
        metrics[key+'Forecast']=forecast;
        metrics[key+'Actual']=Number(pattern.test(truth.command));
    }
    const hidden={};
    for (const mon of facts.opponent.pokemon) {
        const find=req=>req.side.pokemon.find(m=>m.ident===mon.key);
        const actual=find(truth.request);
        if (!actual||guesses.some(g=>!find(g.request))) continue;
        for (const [name,known] of [['item',mon.item?.last_revealed],['baseAbility',mon.ability],['teraType',mon.tera_type]]) {
            if (!known&&actual[name]) (hidden[name]??=[]).push(p(g=>find(g.request)[name]===actual[name]));
        }
        for (const id of actual.moves) if (!mon.moves.includes(id))
            (hidden.moves??=[]).push(p(g=>find(g.request).moves.includes(id)));
    }
    const speed=req=>req.side.pokemon.filter(m=>m.active).map(m=>m.stats.spe);
    const speeds=speed(truth.request);
    if (speeds.length===2 && guesses.every(g=>speed(g.request).length===2)) {
        hidden.speedOrder=[p(g=>{
            const [a,b]=speed(g.request);
            return Math.sign(a-b)===Math.sign(speeds[0]-speeds[1]);
        })];
    }
    for (const [k,v] of Object.entries(hidden)) metrics[k+'Match']=estimate(v).value;
    return metrics;
}

async function main(n) {
    if (!protocol.stages.includes(n)) throw Error('invalid stage');
    const output=root+'/responses_'+n+'.json';
    if (await fs.stat(output).catch(e=>{if (e.code!=='ENOENT') throw e;})) {
        const report=await verified(output);
        if (report.n!==n||report.trainingEligible!==false) throw Error('invalid response archive');
        console.log('archived response diagnostic',output,report);
        return;
    }
    const ctx=await inputs(true);
    const {id}=await verified(root+'/report_'+n+'.json');
    const source=digest([id,ctx.id,await fs.readFile(__filename,'utf8')]);
    const directory=root+'/responses_'+source;
    await fs.mkdir(directory,{recursive:true});
    const lock=await acquireRunLock(root);
    const begin=Date.now();
    let done=0;
    try {
        const results=await parallel(Array.from({length:n},(_,i)=>i),1,await resources(require('./trial.json')),
            begin+6900000,async(i,lane)=>{
                if (os.freemem()<4*1024**3) throw Error('insufficient available memory');
                const file=directory+'/'+i+'.json';
                try {await fs.access(file);} catch(e) {
                    if (e.code!=='ENOENT') throw e;
                    const a=await verified(root+'/'+i+'_position.json'),b=await verified(root+'/'+i+'_reference.json');
                    if (a.id!==id||b.id!==id||a.i!==i||b.i!==i) throw Error('unexpected source');
                    const row=a.result;
                    let metrics=null;
                    if (!b.result.invalid) {
                        const guesses=predict(ctx.pool,row.view,row.seed,b.result);
                        const truth=await observe(ctx,row,lane.check);
                        if (truth) metrics=score(guesses,truth,observeBeliefs(row.view));
                    }
                    await freeze(file,{source,i,metrics});
                }
                const result=await verified(file);
                if (source!==result.source||result.i!==i) throw Error('different diagnostic version');
                done++;
                const seconds=(Date.now()-begin)/1000;
                if (done%20===0) console.log(done+'/'+n,'elapsed',Math.round(seconds)+'s','eta',Math.round(seconds*(n-done)/done)+'s');
                return result.metrics;
            });
        const rows=results.filter(Boolean);
        const stats={};
        for (const key of new Set(rows.flatMap(Object.keys))) stats[key]=estimate(rows.map(r=>r[key]).filter(Number.isFinite));
        const report={source,n,matched:rows.length,stats,trainingEligible:false};
        await freeze(output,report);
        console.log(rows.length,n,Object.fromEntries(Object.entries(stats).map(([k,v])=>[k,v.value])));
    } finally {await lock.release();}
}
if (require.main===module) main(Number(process.argv[2])).catch(e=>{console.error(e.stack);process.exitCode=1;});
module.exports={semantic,predict,score};
