'use strict';

const fs=require('node:fs/promises');
const os=require('node:os');
const {inputs}=require('./curve_live');
const {start,Branches}=require('./live_search');
const {resources,parallel}=require('./scheduler');
const {digest,publish}=require('../tools/entity_trial');
const {freeze}=require('./matched_scale');
const {verified}=require('./native');
const {acquireRunLock,inferenceSeed,seedTuple}=require('../tools/counterfactual_rollout');
const {WeightedWorlds}=require('./weighted_worlds');
const {responses,Leaf}=require('./strategy_leaf');
const {InvalidBranch}=require('./rollout_pair');
const {screen,canonical}=require('./expanded_actions');
const {category}=require('./interventions');
const {estimate}=require('./rollout_report');

const run=process.env.PORYGON_DECISION_RUN??'run_0573_decision_audit_v2';
if (!/^run_[a-z0-9_]+$/.test(run)) throw Error('invalid decision audit name');
const root='models/diagnostics/'+run;
const opponents=['champion','defense','forecast','raw'];
const protocol={seed:573000000,opponents,stages:[32,250,1000,5000],width:8,
    screening:[8,8],depth:[2,4],confirmation:[8,8],minimum:120,coverage:0.75,
    benchmark:['random','tactical','raw','defense','forecast','champion','challenger572']};

function candidates(view,record,msg,ctx) {
    const {played,raw,teacher}=record.detail;
    const commands=new Map();
    const add=c=>commands.set(canonical(c),c);
    add(played);
    const pool=[];
    const shortlist=screen(view,msg,[raw,teacher],ctx.data,ctx.model,(_,picks)=>{
        pool.push(...[...picks].sort((a,b)=>b.score-a.score).map(r=>({command:r.command,kind:r.kind,score:r.score})));
    });
    for (const c of [raw,teacher,...(record.simulated??[])]) add(c);
    const kinds=new Set();
    for (const r of pool) {
        if (!kinds.has(r.kind)) add(r.command);
        kinds.add(r.kind);
    }
    for (const r of pool) add(r.command);
    for (const option of msg.options) add(option.command);
    return {commands:[...commands.values()].slice(0,protocol.width),pool,shortlist:shortlist?.commands??[],
        native:msg.options.map(o=>o.command)};
}

async function collect(ctx,i,check) {
    const lane=i%3,parent=ctx.parents[lane],seed=protocol.seed+i*10;
    const mode=opponents[Math.floor(i/3)%opponents.length];
    const rows=[];
    let other,msg;
    const config={...ctx.config,seed:inferenceSeed(seed,0,5),check};
    const bot=await start(parent,ctx.data,ctx.pool,ctx.model,config);
    try {
        const receive=bot.receive.bind(bot);
        bot.receive=async (...args)=>{
            const m=await receive(...args);
            if (m.type==='action') msg=m;
            return m;
        };
        config.inspect=(view,record)=>rows.push({view,record,msg});
        other=mode==='champion'?await start(parent,ctx.data,ctx.pool,ctx.model,{...config,inspect:null,seed:seed+1}):
            await require('./forecast_player').start(parent,mode,ctx.data);
        const result=await bot.game(0,null,'native',seed,i%2,'historical',other);
        const moves=rows.filter(r=>r.view.phase==='move'&&r.msg.options.length>=2);
        const phase=['opening','middle','late'][Math.floor(i/12)%3];
        const subset=moves.filter(r=>r.record.detail.phase===phase);
        const choices=subset.length?subset:moves;
        if (!choices.length) return {invalid:'no move choice'};
        const {view,record,msg:action}=choices[inferenceSeed(seed,0,6)%choices.length];
        const options=candidates(view,record,action,ctx);
        if (options.commands.length<2) return {invalid:'no alternative'};
        return {i,seed,lane,mode,phase:record.detail.phase,outcome:(result.result.reward+1)/2,
            view,record,...options,trace:rows.map(r=>r.record),disclosures:result.choice_rejections.length};
    } finally {
        await Promise.all([bot.close(),other?.close()]);
    }
}

function order(rows,commands) {
    const total=rows.reduce((s,r)=>s+r.weight,0);
    return commands.map((command,i)=>({command,value:rows.reduce((s,r)=>s+r.weight*r.scores[i],0)/total}))
        .sort((a,b)=>b.value-a.value);
}

async function evaluate(ctx,row,runner,check) {
    const {view,commands,seed}=row;
    async function batch(group,actions,horizon) {
        const worlds=new WeightedWorlds(ctx.pool,seedTuple(seed,group,8));
        const stats=worlds.update(view,performance.now()+2000);
        if (worlds.worlds.length!==8||stats.effective<4) throw new InvalidBranch('weak evidence');
        runner.horizon=horizon;
        const rows=[];
        for (const [j,w] of worlds.worlds.entries()) {
            await check();
            runner.response=responses(j+group);
            const rng=inferenceSeed(seed,group*8+j,9);
            const result=await runner.matched(w,{view,commands:actions},rng,!!(j%2),!row.i&&!j);
            if (result.scores.some(x=>!Number.isFinite(x)||x<0||x>1)) throw Error('invalid reference value');
            rows.push({seed:rng,world:w.key,weight:w.weight,policy:runner.response,reply:result.reply,scores:result.scores});
        }
        return {actions,rows,effective:stats.effective,rank:order(rows,actions)};
    }
    const first=await batch(0,commands,2);
    const finalists=[commands[0],...first.rank.map(r=>r.command).filter(c=>c!==commands[0]).slice(0,3)];
    const second=await batch(1,finalists,4);
    const choice=second.rank.find(r=>r.command!==commands[0]).command;
    const pair=[commands[0],choice];
    // untouched worlds and full battles for both independent checks
    const tests=[await batch(2,pair),await batch(3,pair)];
    const gain=block=>block.rank.find(r=>r.command===choice).value-block.rank.find(r=>r.command===commands[0]).value;
    const gains=tests.map(gain);
    return {first,second,tests,choice,gains,gap:gain(second),gain:(gains[0]+gains[1])/2,
        kind:category(view.request,choice,commands[0]),stable:first.rank[0].command===second.rank[0].command};
}

function summarize(rows) {
    const valid=rows.filter(r=>!r.invalid);
    const selected=valid.filter(r=>r.gap>=0.05);
    const gains=estimate(selected.map(r=>r.gain));
    const repeats=[0,1].map(i=>estimate(selected.map(r=>r.gains[i])));
    const coverage=valid.length/rows.length;
    const passed=coverage>=protocol.coverage && selected.length>=protocol.minimum &&
        gains.approximate95[0]>0 && repeats.every(r=>r.value>0);
    return {attempted:rows.length,coverage,invalid:Object.fromEntries(Object.entries(Object.groupBy(
        rows.filter(r=>r.invalid),r=>r.invalid)).map(([k,v])=>[k,v.length])),
        stable:estimate(valid.map(r=>Number(r.stable))),gains,repeats,passed};
}

async function main(goal,offset=0) {
    if (!protocol.stages.includes(goal)) throw Error('unknown sample size');
    if (offset!==0&&(goal!==250||offset!==1000)) throw Error('unexpected audit block');
    const directory=offset?root+'/confirmation':root;
    const ctx=await inputs(true);
    const id=digest([ctx.id,protocol,offset,await fs.readFile(__filename,'utf8')]);
    await fs.mkdir(directory,{recursive:true});
    const lock=await acquireRunLock(root);
    const begin=Date.now();
    try {
        // completed blocks remain readable after the live engine changes
        const saved=directory+'/report_'+goal+'.json';
        if (await fs.stat(saved).catch(e=>{if (e.code!=='ENOENT') throw e;})) {
            const prior=await verified(directory+'/protocol.json');
            const report=await verified(saved);
            if (report.id!==prior.id||report.attempted!==goal||digest(prior.protocol)!==digest(protocol))
                throw Error('inconsistent archived results');
            console.log('archived reference',saved,report);
            return;
        }
        await freeze(directory+'/protocol.json',{id,protocol,offset,source:ctx.id});
        let done=0,computed=0;
        const rows=await parallel(Array.from({length:goal},(_,i)=>i+offset),2,await resources(require('./trial.json')),
            begin+6900000,async(i,lane)=>{
                const check=async()=>{
                    await lane.check();
                    if (os.freemem()<4*1024**3) throw Error('less than four gibibytes available');
                };
                const load=async(name,fn)=>{
                    const file=directory+'/'+i+'_'+name+'.json';
                    try {await fs.access(file);} catch(e) {
                        if (e.code!=='ENOENT') throw e;
                        await publish(file,{id,i,result:await fn()});
                    }
                    const entry=await verified(file);
                    if (entry.id!==id||entry.i!==i) throw Error('audit source mismatch');
                    return entry.result;
                };
                const row=await load('position',()=>collect(ctx,i,check));
                const result=await load('reference',async()=>{
                    computed++;
                    if (row.invalid) return row;
                    const runner=new Branches(ctx.parents[row.lane],ctx.data);
                    runner.record={cacheHits:0};
                    runner.leaf=new Leaf(ctx.parents[row.lane],ctx.config.net);
                    try {
                        await runner.leaf.start();
                        return await evaluate(ctx,row,runner,check);
                    } catch(e) {
                        if (!(e instanceof InvalidBranch)) throw e;
                        return {invalid:e.message};
                    } finally {await Promise.all([runner.close(),runner.leaf.close()]);}
                });
                const seconds=(Date.now()-begin)/1000;
                done++;
                if (done%5===0||done===goal) console.log(done+'/'+goal,'elapsed',Math.round(seconds)+'s','eta',
                    computed?Math.round(seconds*(goal-done)/computed)+'s':'pending');
                return result;
            });
        const report=summarize(rows);
        await freeze(directory+'/report_'+goal+'.json',{id,...report});
        console.log(report);
    } finally {await lock.release();}
}

if (require.main===module) main(Number(process.argv[2]),Number(process.argv[3]??0)).catch(e=>{console.error(e.stack);process.exitCode=1;});
module.exports={root,protocol,order,summarize,candidates,collect};

