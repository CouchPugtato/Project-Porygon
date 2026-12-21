'use strict';

const fs=require('node:fs/promises');
const {categories,mean,coin,load,registry,describe,match,nested}=require('./matched_pairs');
const {modes,seeds,fit,predict}=require('./action_attention');
const {compare}=require('./preference_model');
const {verified}=require('./native');
const {estimate}=require('./rollout_report');
const {resources,parallel}=require('./scheduler');
const {digest,publish}=require('../tools/entity_trial');
const {acquireRunLock}=require('../tools/counterfactual_rollout');
const {hashFile}=require('../tools/tactical_teacher_smoke');

const root='models/diagnostics/run_0568_matched_scale';
const levels=[250,500,1000,2000,5000];
const slices={1000:'add500',2000:'add1000',5000:'add3000'};
const chance=(gap,k)=>1/(1+Math.exp(-k*gap));
const credit=(p,y)=>p===0?0.5:Number(p*y>0);

function scores(rows,gaps,k) {
    if (gaps.length!==rows.length || !gaps.every(Number.isFinite)) throw Error('invalid prediction');
    return rows.map((r,i)=>{
        const g=gaps[i],y=r.label.repeat,audit=r.label.audit;
        return {kind:r.kind,rank:credit(g,y),independent:audit?credit(g,audit):null,
            brier:chance(-Math.sign(y)*g,k)**2,gain:(Math.sign(g)-r.teacher)*audit/2};
    });
}

function summarize(values) {
    const independent=values.filter(v=>v.independent!==null);
    return {n:values.length,rank:mean(values.map(x=>x.rank)),independentN:independent.length,
        independent:independent.length?mean(independent.map(x=>x.independent)):null,
        brier:mean(values.map(x=>x.brier)),gain:mean(values.map(x=>x.gain))};
}

function report(values) {
    const groups=Object.groupBy(values,r=>r.kind);
    return {...summarize(values),byCategory:Object.fromEntries(categories.filter(k=>groups[k]).map(k=>[k,summarize(groups[k])]))};
}

function baselines(rows,previous) {
    const rules={first:()=>-1,second:()=>1,random:r=>coin(r.key,'baseline')?1:-1,
        tactical:r=>r.teacher,proposal:r=>r.proposal,forecast:r=>r.forecast,
        previous:r=>compare(previous,{actions:r.actions}).gap};
    return Object.fromEntries(Object.entries(rules).map(([name,fn])=>[name,
        report(scores(rows,rows.map(fn),name==='previous'?4:1))]));
}

function predictions(models,rows) {
    return models.map(model=>rows.map(r=>{
        const g=predict(model,r.actions);
        if (!Number.isFinite(g)||Math.abs(g+predict(model,[r.actions[1],r.actions[0]]))>1e-9)
            throw Error('order dependent score');
        return g;
    }));
}
const ensemble=values=>values[0].map((_,i)=>mean(values.map(g=>g[i])));

function evaluate(models,rows,temperature) {
    const runs=predictions(models,rows);
    const gaps=ensemble(runs);
    const values=scores(rows,gaps,temperature);
    return {values,stats:report(values),seeds:runs.map(run=>summarize(scores(rows,run,temperature)))};
}

function scaling(small,large) {
    const delta=field=>estimate(large.values.flatMap((x,i)=>x[field]===null?[]:[x[field]-small.values[i][field]]));
    const rank=delta('rank'),independent=delta('independent'),gain=delta('gain'),brier=delta('brier');
    const improved=large.seeds.filter((s,i)=>s.rank>small.seeds[i].rank &&
        s.independent>small.seeds[i].independent).length;
    const passed=!!independent && independent.n>=80 && rank.value>0 && independent.value>0 &&
        gain.value>0 && brier.value<0 && improved>=2;
    return {rank,independent,gain,brier,improved,passed};
}

async function trainModels(size,rows,validation,check) {
    const variants=[];
    for (const mode of modes) {
        const models=[];
        for (const seed of seeds) {
            await check();
            models.push(fit(rows.slice(0,size),mode,seed));
        }
        const runs=predictions(models,validation);
        const avg=ensemble(runs);
        const choices=[0,1,2,4,8,12,16].map(k=>({k,loss:summarize(scores(validation,avg,k)).brier}));
        const best=choices.sort((a,b)=>a.loss-b.loss)[0];
        variants.push({mode,models,...best});
    }
    return {size,variants};
}

async function freeze(path,state) {
    try {
        const saved=await verified(path);
        if (digest(saved)!==digest(state)) throw Error('frozen benchmark mismatch');
    } catch (error) {
        if (!error.message.startsWith('invalid record ')) throw error;
        try {await fs.access(path);} catch (e) {
            if (e.code!=='ENOENT') throw e;
            await publish(path,state);
            return;
        }
        throw error;
    }
}

async function experiment(size,check) {
    const index=levels.indexOf(size);
    if (index<1) throw Error('unknown scale');
    const dir=root+'/'+size;
    await fs.mkdir(dir,{recursive:true});
    const seen=registry();
    const train=nested(await load('fit',seen));
    const validation=await load('validation',seen);
    for (let i=2;i<=index;i++) {
        const previous=await verified(root+'/'+levels[i-1]+'/report.json');
        if (!previous.passed) throw Error('prior scaling gate failed');
        train.push(...nested(await load(slices[levels[i]],seen)));
    }
    const trainStats=describe(train);
    const validationMatch=match(trainStats,describe(validation));
    if (!validationMatch.passed) throw Error('validation distribution mismatch '+JSON.stringify(validationMatch));
    const sources=await Promise.all([__filename,...['./matched_pairs','./action_attention','./preference_model',
        './contrast_data'].map(k=>require.resolve(k))].map(hashFile));
    const id=digest([sources,seen.hashes,seeds,size]);
    const choices=[];
    for (const n of [levels[index-1],size]) choices.push(await trainModels(n,train,validation,check));
    const modesByLoss=modes.map((mode,i)=>({mode,loss:mean(choices.map(c=>c.variants[i].loss))})).sort((a,b)=>a.loss-b.loss);
    const selected=index===1?modesByLoss[0].mode:(await verified(root+'/500/selection.json')).selected;
    // freeze the complete comparison before opening independent labels
    await freeze(dir+'/selection.json',{id,seeds,choices,selected,modesByLoss});
    const confirmation=await load('confirmation',seen);
    const confirmationMatch=match(trainStats,describe(confirmation));
    const benchmark={validation:describe(validation),confirmation:describe(confirmation),
        hashes:seen.hashes.slice(3,6).concat(seen.hashes.slice(-3)),keys:confirmation.map(x=>x.key)};
    await freeze(root+'/benchmark.json',benchmark);
    const audit={train:trainStats,validationMatch,confirmationMatch,teams:seen.teams.size,seeds:seen.seeds.size};
    await publish(dir+'/audit.json',audit);
    if (!confirmationMatch.passed) throw Error('confirmation distribution mismatch '+JSON.stringify(audit));
    const previous=(await verified(require('./preference_trial').target+'/selection.json')).model;
    const references=baselines(confirmation,previous);
    const results={};
    for (const mode of modes) {
        const comparisons=choices.map(c=>{
            const v=c.variants.find(x=>x.mode===mode);
            return {size:c.size,k:v.k,...evaluate(v.models,confirmation,v.k)};
        });
        const paired=scaling(...comparisons);
        results[mode]={paired,levels:comparisons.map(({values,...r})=>r)};
    }
    const chosen=results[selected];
    const large=chosen.levels[1].stats;
    const passed=chosen.paired.passed && large.rank>references.tactical.rank && large.independent>references.tactical.independent;
    await publish(dir+'/report.json',{id,selected,passed,audit,references,results,benchmark:digest(benchmark)});
    console.log({selected,passed,audit,bench:benchmark.confirmation});
    for (const [key,v] of Object.entries(references)) console.log(key,v.rank,v.independent,v.gain);
    for (const [key,v] of Object.entries(results)) console.log(key,v.levels.map(r=>
        [r.size,r.stats.rank,r.stats.independent,r.stats.gain,r.stats.brier]),v.paired.improved);
}

async function run(size) {
    await fs.mkdir(root,{recursive:true});
    const lock=await acquireRunLock(root);
    try {
        await parallel([size],1,await resources(require('./trial.json')),Date.now()+7000000,(n,lane)=>experiment(n,lane.check));
    } finally {await lock.release();}
}
if (require.main===module) run(Number(process.argv[2])).catch(e=>{console.error(e.stack);process.exitCode=1;});
module.exports={root,scores,summarize,report,scaling,baselines,freeze};

