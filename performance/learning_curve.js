'use strict';

const fs=require('node:fs/promises');
const {verified}=require('./native');
const {load,registry,describe,match,nested,orient,coin,mean,checkRow}=require('./matched_pairs');
const {freeze,scores,report,summarize,scaling,baselines}=require('./matched_scale');
const {train,compare}=require('./preference_model');
const {run:collect}=require('./contrast_data');
const {publish,digest}=require('../tools/entity_trial');
const {inferenceSeed,acquireRunLock}=require('../tools/counterfactual_rollout');
const {hashFile}=require('../tools/tactical_teacher_smoke');
const {resources,parallel}=require('./scheduler');

const root='models/diagnostics/run_0569_learning_curve';
const targets={fresh:300,extra:500,extension:1000,replication:300};
const protocol={
    model:'existing curriculum',seeds:[56901,56911,56921,56931,56941],
    targets,temperatures:[0,1,2,4,8,12,16],sizes:[250,500,1000,2000],
    primary:'1000 versus 500 on fresh teams',
    secondary:'2000 versus 1000 on independent replication only after primary success',
    gate:'higher verified and independent ranking and simulated gain with lower validation calibrated brier error on the independent benchmark',
    consistency:'at least three of five seeds improve both rankings and at least 180 independent decisions',
    distribution:'same matched sampling and distribution thresholds as run 0568',
    regression:'previous benchmark for reporting only',
    live:'after scaling passes compare against agreement search then test the winner on fresh teams against all opponents',
    liveGate:'at least 55 percent against the incumbent with paired two sided p below 0.05',
    resources:{cpuPercent:65,memoryPercent:65,seconds:7000}
};

function lanes(split) {
    if (!Object.hasOwn(targets,split)) throw Error('unknown curve partition');
    return [0,1,2].map(i=>({goal:Math.floor((targets[split]+2-i)/3),
        seed:569000000+Object.keys(targets).indexOf(split)*100000+i*10000,
        path:root+'/'+split+'/'+i+'.json'}));
}

function drawTable(prior) {
    // reserve whole panels before observing outcomes
    const used=new Set(prior);
    const table={};
    for (const split of Object.keys(targets)) {
        table[split]=lanes(split).map(({seed})=>{
            const draws=[];
            for (let n=0;draws.length<4500;n++) {
                const base=inferenceSeed(seed+7000000,n,7);
                const ids=Array.from({length:32},(_,i)=>inferenceSeed(base,i,7));
                if (new Set(ids).size!==32 || ids.some(id=>used.has(id))) continue;
                for (const id of ids) used.add(id);
                draws.push(base);
            }
            return draws;
        });
    }
    return table;
}

async function setup() {
    const seen=registry();
    const fit=nested(await load('fit',seen));
    const validation=await load('validation',seen);
    const regression=await load('confirmation',seen);
    const benchmark=await verified('models/diagnostics/run_0568_matched_scale/benchmark.json');
    if (digest(seen.hashes.slice(3))!==digest(benchmark.hashes) ||
        digest(regression.map(r=>r.key))!==digest(benchmark.keys)) throw Error('regression benchmark changed');
    const hashes=await Promise.all([__filename,...['./preference_model','./correction_model','./contrast_data',
        './matched_scale','./matched_pairs','./action_signal','./preference_data','./rollout_report',
        '../tools/counterfactual_rollout'].map(k=>require.resolve(k))].map(hashFile));
    const draws=drawTable(seen.seeds);
    const manifest={protocol,hashes,source:seen.hashes.slice(),benchmark:digest(benchmark),
        draws:digest(draws),order:digest(fit.map(r=>r.key)),audit:await require('./belief_audit').signature()};
    const id=digest(manifest);
    return {manifest,id,seen,fit,validation,regression,draws};
}

async function readSplit(ctx,split) {
    const rows=[];
    for (const [i,lane] of lanes(split).entries()) {
        const state=await verified(lane.path);
        ctx.source??=state.source;
        if (state.source!==ctx.source || state.id!==digest([state.source,split,i]) ||
            state.seed!==lane.seed || state.rows.length!==lane.goal) throw Error('incompatible or incomplete '+split);
        ctx.seen.hashes.push(digest(state));
        for (const row of state.rows) {
            checkRow(row,ctx.seen);
            const n=Math.floor(row.index/2);
            const seed=ctx.draws[split][i][n];
            if (row.index!==2*n+(n+i)%2 || row.groups.flat().some((r,j)=>r.seed!==inferenceSeed(seed,j,7)))
                throw Error('unexpected paired seeds');
            rows.push({...orient(row,coin(row.key,'order567')),lane:i});
        }
    }
    return rows;
}

function predictions(models,rows) {
    const runs=models.map(model=>rows.map(row=>{
        const gap=compare(model,row).gap;
        if (!Number.isFinite(gap) || Math.abs(compare(model,{actions:row.actions.slice().reverse()}).gap+gap)>1e-10)
            throw Error('invalid action symmetry');
        return gap;
    }));
    return {runs,avg:rows.map((_,i)=>mean(runs.map(run=>run[i])))};
}

function fitOne(rows,seed) {
    // keep independent outcomes and identifiers out of the optimizer
    const examples=rows.map(({actions,label})=>({actions,label:{first:label.first,repeat:label.repeat,confirmed:true}}));
    return train(examples,'curriculum',seed);
}

function evaluate(candidate,rows) {
    const {avg,runs}=predictions(candidate.models,rows);
    const values=scores(rows,avg,candidate.k);
    return {size:candidate.size,values,stats:report(values),
        seeds:runs.map(gaps=>summarize(scores(rows,gaps,candidate.k)))};
}

function decision(a,b) {
    const result=scaling(a,b);
    result.passed=Boolean(result.passed && result.independent.n>=180 && result.improved>=3);
    return result;
}

async function measure(ctx,size,check) {
    const extended=size===2000;
    const dir=root+'/'+size;
    await fs.mkdir(dir,{recursive:true});
    const fit=ctx.fit.concat(nested(await readSplit(ctx,'extra')));
    if (extended) {
        await readSplit(ctx,'fresh');
        fit.push(...nested(await readSplit(ctx,'extension')));
    }
    const candidates=[];
    for (const n of extended?[1000,2000]:[250,500,1000]) {
        const models=[];
        for (const seed of protocol.seeds) {
            await check();
            models.push(fitOne(fit.slice(0,n),seed));
        }
        const {avg}=predictions(models,ctx.validation);
        const options=protocol.temperatures.map(k=>({k,brier:summarize(scores(ctx.validation,avg,k)).brier}));
        const best=options.sort((a,b)=>a.brier-b.brier)[0];
        candidates.push({size:n,models,...best});
    }
    const selection={id:ctx.id,sources:ctx.seen.hashes.slice(),candidates};
    await freeze(dir+'/selection.json',selection);
    const rows=await readSplit(ctx,extended?'replication':'fresh');
    const audit={training:describe(fit),fresh:describe(rows),teams:ctx.seen.teams.size,seeds:ctx.seen.seeds.size};
    audit.distributions=candidates.map(c=>match(describe(fit.slice(0,c.size)),audit.fresh));
    await freeze(dir+'/audit.json',audit);
    if (audit.distributions.some(d=>!d.passed)) throw Error('distribution check failed '+JSON.stringify(audit));
    const results=candidates.map(c=>evaluate(c,rows));
    const primary=decision(results.at(-2),results.at(-1));
    const previous=(await verified(require('./preference_trial').target+'/selection.json')).model;
    const summary={id:ctx.id,selection:digest(selection),audit,primary,passed:primary.passed,
        hashes:ctx.seen.hashes,references:baselines(rows,previous),
        trend:extended?null:decision(results[0],results[1]),
        levels:results.map(({values,...r})=>r),regression:candidates.map(c=>evaluate(c,ctx.regression).stats)};
    await freeze(dir+'/report.json',summary);
    console.log(audit,primary);
    for (const {size,stats} of results) console.log(size,stats.rank,stats.independent,stats.gain,stats.brier);
}

async function main(action,limit) {
    await fs.mkdir(root,{recursive:true});
    const ctx=await setup();
    const path=root+'/protocol.json';
    if (action==='register') {
        await freeze(path,ctx.manifest);
        console.log(ctx.id,describe(ctx.fit),ctx.seen.teams.size);
        return;
    }
    if (digest(await verified(path))!==ctx.id) throw Error('protocol changed');
    if (['extension','replication','2000'].includes(action)) {
        const gate=await verified(root+'/1000/report.json');
        if (gate.id!==ctx.id || !gate.passed) throw Error('primary scaling gate did not pass');
    }
    if (Object.hasOwn(targets,action)) {
        await collect(action,Number(limit),true,{id:ctx.id,targets,destination:root+'/'+action,
            lanes:lanes(action),draws:ctx.draws[action]});
        return;
    }
    if (!['1000','2000'].includes(action)) throw Error('unknown experiment');
    const lock=await acquireRunLock(root);
    try {
        await parallel([Number(action)],1,await resources(require('./trial.json')),Date.now()+7000000,
            (size,lane)=>measure(ctx,size,lane.check));
    } finally {await lock.release();}
}
if (require.main===module) main(process.argv[2],process.argv[3]).catch(e=>{console.error(e.stack);process.exitCode=1;});
module.exports={protocol,lanes,drawTable,decision,fitOne,predictions,root};

