'use strict';

const fs=require('node:fs/promises');
const {dir}=require('./strategy_samples');
const {root:sourceRoot,seedFor,blocks,split:partition}=require('./strategy_data');
const {verified}=require('./native');
const {file,predict}=require('./search_value');
const {parallel,resources}=require('./scheduler');
const {publish,digest}=require('../tools/entity_trial');
const {hashFile}=require('../tools/tactical_teacher_smoke');
const {acquireRunLock}=require('../tools/counterfactual_rollout');

const root='models/diagnostics/run_0539_strategy_value';
const output=root+'/value.json';
const sigmoid=x=>1/(1+Math.exp(-x));
const variants=['refit','strategic','paired','encoder'];
const mean=a=>a.reduce((s,v)=>s+v,0)/a.length;

function input(row,kind) {
    if (kind==='refit') return row.x.slice(0,10);
    return kind==='encoder'?row.x.concat(row.embedding):row.x;
}

function initialize(rows,kind) {
    const d=input(rows[0],kind).length;
    const mu=Array(d).fill(0),scale=mu.slice();
    for (const row of rows) {
        const x=input(row,kind);
        for (let i=0;i<d;i++) {
            mu[i]+=x[i]/rows.length;
            scale[i]+=x[i]*x[i]/rows.length;
        }
    }
    for (let i=0;i<d;i++) scale[i]=1/Math.sqrt(Math.max(0.0025,scale[i]-mu[i]*mu[i]));
    const weights=Array.from({length:12},(_,j)=>Array.from({length:d+2},(_,i)=>
        0.35*Math.sin(73*i+29*j*j+i*j)/Math.sqrt(d)));
    return {kind,mu,scale,weights,temperature:1};
}

function normalize(net,row) {
    const x=input(row,net.kind);
    if (x.length!==net.mu.length) throw Error('wrong evaluator width');
    const z=new Float64Array(x.length+1);
    for (let i=0;i<x.length;i++) z[i]=Math.min(5,Math.max(-5,(x[i]-net.mu[i])*net.scale[i]));
    z[x.length]=1;
    return z;
}

function forward(net,x,h) {
    let z=0;
    for (let j=0;j<net.weights.length;j++) {
        const w=net.weights[j];
        let a=0;
        for (let i=0;i<x.length;i++) a+=x[i]*w[i];
        h[j]=Math.tanh(a);
        z+=h[j]*w[x.length];
    }
    return z;
}

function value(net,row) {
    if (net.kind==='original') return predict(net.weights,row.x.slice(0,10));
    return sigmoid(forward(net,normalize(net,row),new Float64Array(net.weights.length))/net.temperature);
}

function update(net,x,h,step) {
    for (let j=0;j<h.length;j++) {
        const w=net.weights[j];
        const grad=step*w[x.length]*(1-h[j]**2);
        for (let i=0;i<x.length;i++) w[i]+=grad*x[i];
        w[x.length]+=step*h[j];
    }
}

function metrics(net,sample) {
    const bins=Array.from({length:10},()=>({n:0,expected:0,actual:0}));
    let brier=0,loss=0,n=0,correct=0;
    const errors=[];
    for (const game of sample.rows) {
        let error=0;
        for (const row of game) {
            const p=value(net,row),y=row.y;
            if (!Number.isFinite(p)) throw Error('invalid value');
            const bin=bins[Math.min(9,Math.floor(10*p))];
            bin.n++;
            bin.expected+=p;
            bin.actual+=y;
            error+=(y-p)**2;
            loss-=y*Math.log(Math.max(1e-9,p))+(1-y)*Math.log(Math.max(1e-9,1-p));
            correct+=Number((p>=0.5)===(y>=0.5));
            n++;
        }
        brier+=error;
        errors.push(error/game.length);
    }
    let decisive=0,rank=0;
    for (const [a,b] of sample.pairs) {
        if (a.y===b.y) continue;
        const gap=(a.y-b.y)*(value(net,a)-value(net,b));
        rank+=gap===0?0.5:Number(gap>0);
        decisive++;
    }
    const calibration=bins.reduce((s,b)=>s+Math.abs(b.expected-b.actual),0)/n;
    return {games:errors.length,n,brier:brier/n,gameBrier:mean(errors),loss:loss/n,accuracy:correct/n,
        calibration,bins,paired:sample.pairs.length,decisive,rank:decisive?rank/decisive:null};
}

async function fit(kind,fitData,selection,check) {
    const rows=fitData.rows.flat(),net=initialize(rows,kind);
    const encode=r=>({x:normalize(net,r),y:r.y});
    const samples=rows.map(encode);
    const pairs=['paired','encoder'].includes(kind)?fitData.pairs.map(p=>p.map(encode)):[];
    const h=new Float64Array(net.weights.length),other=h.slice();
    let random=53901;
    const rand=()=>((random=Math.imul(random,1664525)+1013904223>>>0)/4294967296);
    let best=null;
    for (let epoch=1;epoch<=16;epoch++) {
        const rate=(kind==='encoder'?0.003:0.008)/(1+epoch/6);
        for (let k=0;k<samples.length;k++) {
            if (!(k%4096)) await check();
            const j=k+Math.floor(rand()*(samples.length-k));
            [samples[k],samples[j]]=[samples[j],samples[k]];
            const {x,y}=samples[k];
            update(net,x,h,rate*(y-sigmoid(forward(net,x,h))));
            if (pairs.length && k%12===0) {
                // common chance and reply for the two observed successor positions
                const [a,b]=pairs[Math.floor(rand()*pairs.length)];
                const left=forward(net,a.x,h),right=forward(net,b.x,other);
                const gap=a.y===b.y?0:Math.sign(a.y-b.y)-Math.tanh((left-right)/2);
                update(net,a.x,h,rate*(a.y-sigmoid(left)+0.5*gap));
                update(net,b.x,other,rate*(b.y-sigmoid(right)-0.5*gap));
            }
        }
        const score=metrics(net,selection);
        if (!best || score.gameBrier<best.selection.gameBrier)
            best={epoch,net:structuredClone(net),selection:score};
        if (epoch-best.epoch>=5) break;
    }
    for (const temperature of [0.8,0.9,1.1,1.2,1.4]) {
        const trial={...best.net,temperature};
        const score=metrics(trial,selection);
        if (score.gameBrier<best.selection.gameBrier) best={epoch:best.epoch,net:trial,selection:score};
    }
    return best;
}

async function load() {
    const manifest=await verified(dir+'/manifest.json');
    const data={fit:{rows:[],pairs:[]},selection:{rows:[],pairs:[]},test:{rows:[],pairs:[]}};
    const seen=new Set(),teams=new Set(),expected=new Map();
    for (let block=0;block<blocks;block++)
        for (let lane=0;lane<3;lane++) expected.set(seedFor(lane,block),partition(block));
    for (const {seed,id,split,hash} of manifest.files) {
        const path=sourceRoot+'/'+seed+'.json';
        if (expected.get(seed)!==split || await hashFile(path)!==hash) throw Error('split or source mismatch');
        const source=await verified(path);
        for (const game of source.games) {
            const roster=game.trace.find(e=>e.active).side.pokemon;
            const key=digest(roster.map(p=>p.details).sort());
            if (teams.has(key)) throw Error('repeated team draw');
            teams.add(key);
        }
        const sample=await verified(dir+'/'+seed+'.json');
        if (sample.id!==id || seen.has(seed) || sample.rows.length!==60) throw Error('invalid sample block');
        seen.add(seed);
        data[split].rows.push(...sample.rows);
        data[split].pairs.push(...sample.pairs);
    }
    if (seen.size!==84) throw Error('incomplete strategy data');
    return {manifest,data};
}

async function run() {
    await fs.mkdir(root,{recursive:true});
    const lock=await acquireRunLock(root);
    try {
        const {manifest,data}=await load();
        const id=digest([manifest,await hashFile(__filename),await hashFile(file)]);
        const original={kind:'original',weights:(await verified(file)).weights};
        const trained=await parallel(variants,1,await resources(require('./trial.json')),Date.now()+7200000,async(kind,lane)=>{
            const trial=await fit(kind,data.fit,data.selection,lane.check);
            console.log(kind,trial.epoch,trial.selection.gameBrier,trial.selection.rank);
            return trial;
        });
        // selection complete before any held out scores are computed
        const best=trained.reduce((winner,trial)=>{
            // require measurable error reduction before paying for a separate encoder
            const cost=trial.net.kind==='encoder'?0.001:0;
            return trial.selection.gameBrier+cost<winner.selection.gameBrier?trial:winner;
        });
        const results=[{net:original},...trained].map(r=>({kind:r.net.kind,epoch:r.epoch,
            selection:r.selection,test:metrics(r.net,data.test)}));
        const selected=results.find(r=>r.kind===best.net.kind);
        const passed=selected.test.gameBrier<results[0].test.gameBrier && selected.test.loss<results[0].test.loss;
        const report={id,results,passed,net:best.net,trainingPositions:data.fit.rows.flat().length,trainingGames:data.fit.rows.length,trainingPairs:data.fit.pairs.length};
        await publish(output,report);
        console.table(results.map(({kind,test:{gameBrier,brier,loss,accuracy,calibration,rank,decisive}})=>
            ({kind,gameBrier,brier,loss,accuracy,calibration,rank,decisive})));
        console.log('selected',selected.kind,'passed',passed);
    } finally {await lock.release();}
}

if (require.main===module) run().catch(e=>{console.error(e.stack.slice(0,900));process.exitCode=1;});
module.exports={fit,value,metrics,initialize,output};

