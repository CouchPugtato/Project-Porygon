'use strict';

const fs=require('node:fs/promises');
const {verified}=require('./native');
const {models}=require('./search_data');
const {root,seedFor,split,games}=require('./strategy_data');
const {Encoder}=require('./strategy_samples');
const {output}=require('./strategy_value');
const {prior}=require('./rollout_world');
const {settings}=require('./forecast_player');
const {Rollouts,InvalidBranch}=require('./rollout_pair');
const {choosePosition,panels,delta}=require('./action_signal');
const {wilson,estimate}=require('./rollout_report');
const {parallel,resources}=require('./scheduler');
const {digest,publish}=require('../tools/entity_trial');
const {hashFile}=require('../tools/tactical_teacher_smoke');
const {acquireRunLock,inferenceSeed}=require('../tools/counterfactual_rollout');
const {resume}=require('../tools/entity_scale');

const dir='models/diagnostics/run_0548_preference_data';
const plan={seed:54801,firstBlock:6,gateEnd:12,end:28,margin:3/8,harder:2/8,minimum:96,agreement:0.65};
const file=i=>dir+'/block_'+i+'.json';
const mean=a=>a.reduce((n,x)=>n+x,0)/a.length;

function assess(groups) {
    const seeds=groups.flat().map(r=>r.seed);
    if (new Set(seeds).size!==seeds.length) throw Error('overlapping simulations');
    const gaps=groups.map(g=>delta(g));
    const first=gaps[0];
    if (gaps.length===1) return {first,confirmed:false};
    if (gaps.length<3 || gaps.length>4) throw Error('incomplete confirmation');
    const repeat=mean(gaps.slice(1,3));
    const confirmed=first*repeat>0 && Math.abs(repeat)>=0.125;
    if (confirmed!==(gaps.length===4)) throw Error('missing or unexpected audit');
    return {first,repeat,confirmed,audit:gaps[3]};
}

function summarize(states) {
    const rows=states.flatMap(s=>s.rows);
    if (new Set(rows.map(r=>r.team)).size!==rows.length || new Set(rows.map(r=>r.key)).size!==rows.length)
        throw Error('duplicate training team or position');
    const labels=rows.map(r=>assess(r.groups));
    const selected=labels.filter(r=>Math.abs(r.first)>=plan.margin);
    if (selected.some(r=>r.repeat===undefined)) throw Error('unverified high margin');
    const decisive=selected.filter(r=>r.repeat!==0);
    const agreement=wilson(decisive.filter(r=>r.first*r.repeat>0).length,decisive.length);
    const switches=selected.filter(r=>r.first>0);
    const gain=estimate(switches.map(r=>r.repeat));
    const confirmed=selected.filter(r=>r.confirmed);
    const verifiedSwitch=confirmed.filter(r=>r.first>0);
    const audit=estimate(verifiedSwitch.map(r=>r.audit));
    const passed=Boolean(agreement && agreement.n>=plan.minimum && agreement.rate>=plan.agreement &&
        agreement.interval[0]>0.5 && gain?.value>0 && audit?.value>0);
    return {attempts:states.reduce((n,s)=>n+s.next,0),screened:rows.length,selected:selected.length,
        pairs:rows.reduce((n,r)=>n+r.groups.length*8,0),ties:selected.length-decisive.length,agreement,
        gain,confirmed:confirmed.length,audit,passed};
}

async function label(ctx,game,i,check) {
    const row=await choosePosition(game,ctx);
    if (!row) return {reason:'no disagreement'};
    const seed=inferenceSeed(plan.seed,i*1000+game.index,3);
    const groups=[];
    const append=async count=>{
        const result=await panels(ctx,row,seed,check,groups.length,count);
        if (result.reason) return false;
        groups.push(...result.panels);
        return true;
    };
    if (!await append(1)) return {reason:'weak screen evidence'};
    const first=delta(groups[0]);
    const cutoff=i<3*plan.gateEnd?plan.margin:plan.harder;
    if (Math.abs(first)>=cutoff) {
        if (!await append(2)) return {reason:'weak repeat evidence'};
        const repeat=mean(groups.slice(1).map(g=>delta(g)));
        // the last group measures transfer and never selects the label
        if (first*repeat>0 && Math.abs(repeat)>=0.125 && !await append(1)) return {reason:'weak audit evidence'};
    }
    const {view,...input}=row;
    const team=digest(game.trace.find(e=>e.active).side.pokemon.map(p=>p.details).sort());
    return {...input,index:game.index,team,key:digest(view),turn:view.turn,groups};
}

async function collect(stage) {
    if (!['gate','scale'].includes(stage)) throw Error('expected gate or scale');
    await fs.mkdir(dir,{recursive:true});
    const lock=await acquireRunLock(dir);
    try {
        const parents=await models(),pool=await prior(),data=await settings();
        const {model}=await verified('models/diagnostics/run_0511_corrections/model2.json');
        const {net}=await verified(output);
        const manifest=await verified(root+'/manifest.json');
        const hashes=await Promise.all([__filename,'build-local/live-expanded/resident.exe',...['./action_signal',
            './strategy_samples','./weighted_worlds','./observed_board','./expanded_actions','./rollout_pair',
            './strategy_leaf','./strategy_features','./strategy_value','./rollout_report',
            '../external/pokemon-showdown/dist/sim/battle'].map(f=>require.resolve(f))].map(hashFile));
        const id=digest([hashes,plan,parents,data.id,pool.hash,manifest,net,model]);
        if (stage==='scale') {
            const gate=await verified(dir+'/gate.json');
            if (!gate.passed || gate.id!==id) throw Error('no matching reliability pass');
        }
        const start=Date.now();
        const end=stage==='gate'?plan.gateEnd:plan.end;
        const jobs=Array.from({length:3*(end-plan.firstBlock)},(_,k)=>k+3*plan.firstBlock);
        let completed=0,reused=0;
        const states=await parallel(jobs,2,await resources(require('./trial.json')),start+7200000,async(i,lane)=>{
            const parent=parents[i%3],block=Math.floor(i/3),seed=seedFor(i%3,block);
            const state=await resume(file(i),digest([id,i]),{seed,split:split(block),rows:[],next:0,rejected:{}});
            reused+=state.next;
            if (state.next===games) return state;
            const source=root+'/'+seed+'.json',meta=manifest.sources.find(s=>s.seed===seed);
            if (meta?.split!==state.split || await hashFile(source)!==meta.hash) throw Error('wrong source');
            const battles=(await verified(source)).games;
            if (battles.length!==games) throw Error('incomplete battle block');
            const encoder=new Encoder(parent),runner=new Rollouts(parent,data);
            const ctx={pool,data,model,net,encoder,runner};
            try {
                await encoder.start();
                while (state.next<games) {
                    await lane.check();
                    let result;
                    try {result=await label(ctx,battles[state.next],i,lane.check);}
                    catch (e) {
                        if (!(e instanceof InvalidBranch)) throw e;
                        result={reason:e.message};
                    }
                    if (result.reason) state.rejected[result.reason]=(state.rejected[result.reason]??0)+1;
                    else state.rows.push(result);
                    state.next++;
                    completed++;
                    if (state.next%5===0) await publish(file(i),state);
                    if (completed%30===0) {
                        const elapsed=(Date.now()-start)/1000;
                        console.log('preferences',completed+reused,'of',games*jobs.length,Math.round(elapsed)+'s',
                            'eta',Math.round(elapsed*(games*jobs.length-completed-reused)/completed)+'s');
                    }
                }
                return state;
            } finally {await Promise.all([encoder.close(),runner.close()]);}
        });
        const report=stage==='gate'?summarize(states):{blocks:jobs,rows:states.reduce((n,s)=>n+s.rows.length,0)};
        await publish(dir+'/'+stage+'.json',{id,plan,...report});
        console.log(report);
    } finally {await lock.release();}
}
if (require.main===module) collect(process.argv[2]).catch(e=>{console.error(e.stack.slice(0,950));process.exitCode=1;});
module.exports={assess,summarize,plan,dir,file};

