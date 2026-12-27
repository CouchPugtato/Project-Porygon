'use strict';

const fs=require('node:fs/promises');
const os=require('node:os');
const {verified}=require('./native');
const {inputs}=require('./curve_live');
const {collect,order}=require('./decision_audit');
const {firstIndex,eligible,features,label,split,fit}=require('./search_student');
const {WeightedWorlds}=require('./weighted_worlds');
const {Branches}=require('./live_search');
const {Leaf,responses}=require('./strategy_leaf');
const {InvalidBranch}=require('./rollout_pair');
const {parallel,resources}=require('./scheduler');
const {freeze}=require('./matched_scale');
const {digest}=require('../tools/entity_trial');
const {acquireRunLock,inferenceSeed,seedTuple}=require('../tools/counterfactual_rollout');
const {hashFile}=require('../tools/tactical_teacher_smoke');

const dir='models/diagnostics/run_0578_student_pairs';
const sizes=[60,300,600,1200,1800,2400];

async function teach(ctx,i,check) {
    const row=await collect(ctx,i,check);
    const sample={i,seed:573000000+10*i,source:'independent_search_teacher',split:split(i)};
    if (row.invalid||!eligible(row.view)) return {...sample,reason:row.invalid??'single slot'};
    const {view,commands,seed}=row;
    if (seed!==sample.seed) throw Error('unexpected teacher draw');
    const runner=new Branches(ctx.parents[row.lane],ctx.data);
    runner.record={cacheHits:0};
    runner.leaf=new Leaf(ctx.parents[row.lane],ctx.config.net);
    async function panel(group,actions,horizon) {
        const beliefs=new WeightedWorlds({...ctx.pool,rebuild:true},seedTuple(seed,group,8));
        const {effective}=beliefs.update(view,performance.now()+2000);
        if (beliefs.worlds.length!==8||effective<4) throw new InvalidBranch('weak evidence');
        runner.horizon=horizon;
        const rows=[];
        for (const [j,world] of beliefs.worlds.entries()) {
            await check();
            runner.response=responses(j+group);
            const rng=inferenceSeed(seed,group*8+j,9);
            const {scores}=await runner.matched(world,{view,commands:actions},rng,Boolean(j%2));
            if (scores.some(x=>!Number.isFinite(x)||x<0||x>1)) throw Error('invalid teacher score');
            rows.push({seed:rng,world:world.key,weight:world.weight,scores});
        }
        return {rows,effective,actions,rank:order(rows,actions)};
    }
    try {
        await runner.leaf.start();
        const first=await panel(0,commands,2);
        const final=[commands[0],...first.rank.map(r=>r.command).filter(c=>c!==commands[0]).slice(0,3)];
        const second=await panel(1,final,4);
        const best=second.rank[0];
        if (best.command!==first.rank[0].command) return {...sample,reason:'depth disagreement'};
        const alternative=second.rank.find(r=>r.command!==commands[0]);
        const pair=[commands[0],alternative.command];
        if (Math.abs(alternative.value-second.rank.find(r=>r.command===commands[0]).value)<0.05)
            return {...sample,reason:'small margin'};
        const actions=features(view,pair);
        if (!actions) return {...sample,reason:'incomplete action'};
        const tests=[await panel(2,pair),await panel(3,pair)];
        const target=label(first,second,tests);
        if (!target) return {...sample,reason:'unconfirmed'};
        return {...sample,reason:'confirmed',actions,label:target,pair,phase:row.phase,viewHash:digest(view),first,second,tests};
    } catch(e) {
        if (!(e instanceof InvalidBranch)) throw e;
        return {...sample,reason:e.message};
    } finally {await Promise.all([runner.close(),runner.leaf.close()]);}
}

async function run(count) {
    if (!sizes.includes(count)) throw Error('unknown teacher sample count');
    const ctx=await inputs(true);
    const files=await Promise.all([__filename,...['./search_student','./decision_audit','./rollout_report',
        './correction_model','./preference_data'].map(name=>require.resolve(name))].map(hashFile));
    const id=digest([ctx.id,files,firstIndex,sizes]);
    await fs.mkdir(dir,{recursive:true});
    const lock=await acquireRunLock(dir);
    try {
        await freeze(dir+'/plan.json',{id,context:ctx.id,files,firstIndex,sizes});
        for (const previous of sizes.filter(n=>n<count)) {
            const file=dir+'/report_'+previous+'.json';
            if (await fs.stat(file).catch(e=>{if (e.code!=='ENOENT') throw e;})) {
                const report=await verified(file);
                if (report.id!==id||report.holdout) throw Error('teacher holdout already evaluated or source changed');
            }
        }
        const start=Date.now();
        let done=0,accepted=0,computed=0;
        const jobs=Array.from({length:count/5},(_,i)=>i);
        const results=await parallel(jobs,2,await resources(require('./trial.json')),start+6900000,async(k,lane)=>{
            const check=async()=>{
                await lane.check();
                if (os.freemem()<4*1024**3) throw Error('memory reserve exhausted');
            };
            const block=[];
            for (let j=0;j<5;j++) {
                const i=firstIndex+k*5+j;
                const file=dir+'/'+i+'.json';
                if (!await fs.stat(file).catch(e=>{if (e.code!=='ENOENT') throw e;})) {
                    await freeze(file,{id,row:await teach(ctx,i,check)});
                    computed++;
                }
                const data=await verified(file);
                const {row}=data;
                if (data.id!==id||row.i!==i) throw Error('different teacher source');
                if (row.label) {
                    if (digest(label(row.first,row.second,row.tests))!==digest(row.label)) throw Error('different teacher label');
                    accepted++;
                }
                block.push(row);
                if (++done%20===0) console.log(done+'/'+count,accepted,'accepted',Math.round((Date.now()-start)/1000)+'s',
                    'eta',computed?Math.round((Date.now()-start)/1000*(count-done)/computed)+'s':'pending');
            }
            return block;
        });
        const rows=results.flat();
        const reasons=Object.fromEntries(Object.entries(Object.groupBy(rows,r=>r.reason)).map(([k,v])=>[k,v.length]));
        const report={id,count,reasons,...fit(rows)};
        await freeze(dir+'/report_'+count+'.json',report);
        console.log({...report,model:undefined});
    } finally {await lock.release();}
}
if (require.main===module) run(Number(process.argv[2])).catch(e=>{console.error(e.stack.slice(0,1200));process.exitCode=1;});
module.exports={run,dir,sizes};
