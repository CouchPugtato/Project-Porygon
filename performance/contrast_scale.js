'use strict';

const fs=require('node:fs/promises');
const {targets,file}=require('./contrast_data');
const {verified}=require('./native');
const {train,compare}=require('./preference_model');
const {assess}=require('./preference_data');
const {estimate,wilson}=require('./rollout_report');
const {parallel,resources}=require('./scheduler');
const {digest,publish}=require('../tools/entity_trial');
const {acquireRunLock}=require('../tools/counterfactual_rollout');
const {hashFile}=require('../tools/tactical_teacher_smoke');

const dir='models/diagnostics/run_0566_contrast_scale';
const sizes=[250,500];
const mean=xs=>xs.reduce((s,x)=>s+x,0)/xs.length;
const probability=(gap,scale)=>1/(1+Math.exp(-scale*gap));

async function dataset(split,registry) {
    const rows=[];
    for (const [i,count] of targets[split].entries()) {
        const state=await verified(file(split,i));
        const seed=565000000+Object.keys(targets).indexOf(split)*100000+i*10000;
        if (state.seed!==seed || state.id!==digest([state.source,split,i]) || state.rows.length!==count ||
            registry.source && registry.source!==state.source) throw Error('incomplete or incompatible '+split);
        registry.source=state.source;
        registry.hashes.push(digest(state));
        for (const row of state.rows) {
            if (registry.teams.has(row.team) || registry.views.has(row.key)) throw Error('repeated team or decision');
            registry.teams.add(row.team);
            registry.views.add(row.key);
            if (!row.label.confirmed || digest(assess(row.groups))!==digest(row.label) ||
                row.commands[0]===row.commands[1] || !Number.isFinite(row.uncertainty)) throw Error('invalid action evidence');
            rows.push({...row,lane:i});
        }
    }
    return rows;
}

function nested(rows) {
    // alternating draws within each action and player stratum
    const buckets=new Map();
    for (const row of rows) {
        const key=[row.lane,row.kind,row.challenge,Math.sign(row.label.repeat)].join('/');
        if (!buckets.has(key)) buckets.set(key,[]);
        buckets.get(key).push(row);
    }
    const flat=[...buckets.keys()].sort().flatMap(key=>buckets.get(key).sort((a,b)=>a.key.localeCompare(b.key)));
    return [...flat.filter((_,i)=>i%2===0),...flat.filter((_,i)=>i%2===1)];
}

function fit(rows,mode) {
    if (mode==='base') return train(rows,'curriculum');
    const enhanced=rows.map(r=>({...r,actions:r.enhanced}));
    const warm=train(enhanced,'high');
    const stats=new Map();
    for (const r of enhanced) {
        const bucket=stats.get(r.kind)??{n:0,correct:0};
        bucket.n++;
        bucket.correct+=Number(compare(warm,r).gap*r.label.repeat>0);
        stats.set(r.kind,bucket);
    }
    const examples=enhanced.map(r=>{
        const group=stats.get(r.kind);
        const accuracy=(group.correct+2)/(group.n+4);
        const challenge=compare(warm,r).gap*r.label.repeat<=0;
        const easy=Math.abs(r.label.first)>=0.375 || accuracy>=0.7 && challenge;
        // shrink noisy differences and retain confident mistakes for the next pass
        const weight=Math.abs(r.label.repeat)/(Math.abs(r.label.repeat)+r.uncertainty);
        const target=r.label.repeat*weight;
        const label={confirmed:true,first:Math.sign(target)*(easy?0.5:0.25),repeat:target};
        return {actions:r.actions,label};
    });
    return train(examples,'curriculum');
}

function predict(model,rows,mode) {
    return rows.map(row=>compare(model,{actions:mode==='base'?row.actions:row.enhanced}).gap);
}

function metrics(rows,gaps,scale) {
    const ranking=rows.map((r,i)=>Number(gaps[i]*r.label.repeat>0));
    const independent=rows.flatMap((r,i)=>r.label.audit?[Number(gaps[i]*r.label.audit>0)]:[]);
    const interval=a=>wilson(a.filter(Boolean).length,a.length);
    const errors=rows.map((r,i)=>(probability(gaps[i],scale)-Number(r.label.repeat>0))**2);
    return {verified:interval(ranking),independent:interval(independent),brier:mean(errors),
        auditMse:mean(rows.map((r,i)=>(r.label.audit-gaps[i])**2)),
        gain:estimate(rows.map((r,i)=>gaps[i]>0?r.label.audit:0))};
}

function improvement(rows,small,large) {
    const rankDiff=field=>estimate(rows.flatMap((r,i)=>{
        const y=r.label[field];
        return y?[Number(large[i]*y>0)-Number(small[i]*y>0)]:[];
    }));
    const verified=rankDiff('repeat'),independent=rankDiff('audit');
    const gain=estimate(rows.map((r,i)=>r.label.audit*(Number(large[i]>0)-Number(small[i]>0))));
    const passed=verified.value>0 && independent?.value>0 && gain.value>0;
    return {verified,independent,gain,passed};
}

async function evaluate(check) {
    const registry={hashes:[],teams:new Set(),views:new Set()};
    const training=nested(await dataset('fit',registry));
    const validation=await dataset('validation',registry);
    const id=digest([registry.hashes,await hashFile(__filename),await hashFile(require.resolve('./preference_model'))]);
    const choices=[];
    for (const mode of ['base','interaction']) {
        const candidates=[];
        for (const size of sizes) {
            await check();
            const model=fit(training.slice(0,size),mode);
            const gaps=predict(model,validation,mode);
            const calibrated=[0,1,2,4,8,12].map(scale=>({scale,stats:metrics(validation,gaps,scale)}))
                .sort((a,b)=>a.stats.brier-b.stats.brier)[0];
            candidates.push({model,size,...calibrated});
        }
        choices.push({mode,candidates,loss:mean(candidates.map(c=>c.stats.brier))});
    }
    const {mode,candidates}=choices.sort((a,b)=>a.loss-b.loss)[0];
    const validationResults=choices.map(c=>({mode:c.mode,loss:c.loss,stats:c.candidates.map(x=>x.stats)}));
    const selection={id,mode,candidates,validationResults};
    await publish(dir+'/selection.json',selection);
    const confirmation=await dataset('confirmation',registry);
    const predictions=candidates.map(c=>predict(c.model,confirmation,mode));
    const results=candidates.map((c,i)=>({size:c.size,scale:c.scale,...metrics(confirmation,predictions[i],c.scale)}));
    const baseline=await verified(require('./preference_trial').target+'/selection.json');
    const previous=metrics(confirmation,predict(baseline.model,confirmation,'base'),4);
    const paired=improvement(confirmation,...predictions);
    const passed=!!paired.passed && results[1].brier<results[0].brier;
    const report={id,mode,selection:digest(selection),sources:registry.hashes,results,previous,paired,passed};
    await publish(dir+'/report.json',report);
    console.log(JSON.stringify({mode,results,previous,paired,passed},null,2));
}

async function run() {
    await fs.mkdir(dir,{recursive:true});
    const lock=await acquireRunLock(dir);
    try {
        await parallel([0],1,await resources(require('./trial.json')),Date.now()+7200000,(_,lane)=>evaluate(lane.check));
    } finally {await lock.release();}
}
if (require.main===module) run().catch(e=>{console.error(e.stack);process.exitCode=1;});
module.exports={dir,fit,metrics,nested,improvement,predict};
