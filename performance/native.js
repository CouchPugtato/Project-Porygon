'use strict';

const fs = require('node:fs/promises');
const path = require('node:path');
const {Resident,teacher} = require('./resident');
const {parallel,resources} = require('./scheduler');
const {digest,read,publish} = require('../tools/entity_trial');
const {resume} = require('../tools/entity_scale');
const {acquireRunLock} = require('../tools/counterfactual_rollout');
const {hashFile} = require('../tools/tactical_teacher_smoke');
const {root} = require('./decisions');

const format = 'gen9randomdoublesbattle';

async function verified(file) {
    const record = await read(file);
    if (!record || digest(record.state)!==record.checksum) throw Error('invalid record '+file);
    return record.state;
}

async function leaders() {
    return (await verified(path.join(root,'run_0484_imitation_confirmation/report.json'))).profiles;
}

// compare both seats together and keep the same battles across profiles
function compare(rows,base) {
    if (!rows.length || rows.length!==base.length || rows.length%2) throw Error('incomplete comparison');
    let wins=0, draws=0, decisions=0;
    const gains = [], sides=[0,0], seeds={};
    const seen = new Set();
    for (let i=0;i<rows.length;i+=2) {
        let delta=0;
        const first=rows[i];
        const key = first.seed+'/'+first.index;
        if (seen.has(key) || first.index%2) throw Error('duplicate or reversed pair');
        seen.add(key);
        for (let j=0;j<2;j++) {
            const r=rows[i+j], b=base[i+j];
            if (r.seed!==first.seed || r.index!==first.index+j || r.index!==b.index || r.seed!==b.seed ||
                r.model!==b.model || r.model!==first.model || ![0,0.5,1].includes(r.score) ||
                ![0,0.5,1].includes(b.score)) throw Error('unmatched battle');
            delta += (r.score-b.score)/2;
            sides[j]+=r.score;
            wins+=r.score===1;
            draws+=r.score===0.5;
            decisions+=r.decisions;
            const seed = seeds[r.model] ??= {score:0,games:0};
            seed.score+=r.score;
            seed.games++;
        }
        gains.push(delta);
    }
    const n=gains.length, gain=gains.reduce((a,b)=>a+b,0)/n;
    const radius=2.04*Math.sqrt(gains.reduce((v,g)=>v+(g-gain)**2,0)/(n*(n-1)));
    return {games:rows.length,wins,draws,decisions,disclosures:rows.flatMap(g=>g.disclosures??[]).length,score:(wins+draws/2)/rows.length,
        sides:sides.map(x=>x/n),seeds,gain,approximate95:n>=32?[gain-radius,gain+radius]:null};
}

async function evaluate(dir,executable,profiles,seed,count,deadline) {
    if (!Number.isInteger(count) || count<2 || count%2 || count>2000) throw Error('invalid game budget');
    await fs.mkdir(dir,{recursive:true});
    const lock=await acquireRunLock(dir);
    try {
        const hashes=await Promise.all([executable,teacher,'build-fresh/showdown_client.exe',__filename,
            require.resolve('./resident'),require.resolve('../tools/tactical_teacher_smoke'),
            require.resolve('../external/pokemon-showdown/dist/sim')].map(hashFile));
        const id=digest({hashes,profiles,format,seed,count});
        const jobs=[];
        for (const opponent of ['random','tactical'])
            for (const profile of profiles)
                for (const [lane,model] of profile.models.entries()) jobs.push({opponent,profile,model,lane});
        let done=0;
        const shards=await parallel(jobs,4,await resources(require('./trial.json')),deadline,async(job,worker)=>{
            const {opponent,profile,model,lane}=job;
            const file=path.join(dir,[profile.name,opponent,model.seed].join('_')+'.json');
            const state=await resume(file,digest([id,job]),{games:[],failures:[]});
            if (model.sha256!==await hashFile(model.checkpoint)) throw Error('checkpoint changed');
            let agent;
            try {
                for (let index=state.games.length;index<count;index++) {
                    await worker.check();
                    if (!agent) {
                        agent=new Resident(model,1,'cpu',null,{executable,mixInference:true,temperature:profile.temperature});
                        await agent.receive(-1,'ready');
                    }
                    const gameSeed=seed+lane*100000;
                    const row={seed:gameSeed,index,model:model.seed};
                    try {
                        const result=await agent.game(0,null,'native',gameSeed,index,opponent);
                        row.score=({win:1,loss:0,draw:0.5})[result.result.result];
                        row.decisions=result.decisions;
                        row.disclosures=result.choice_rejections.map(r=>({player:r.player,kind:r.classification}));
                    } catch (e) {
                        state.failures.push({index,error:e.message});
                        await publish(file,state);
                        throw Error(file+' game '+index+' '+e.message);
                    }
                    state.games.push(row);
                    if ((index+1)%8===0 || index+1===count) await publish(file,state);
                }
            } finally { if (agent) await agent.close(); }
            console.log(++done+'/'+jobs.length,profile.name,opponent,model.seed,state.games.reduce((n,g)=>n+g.score,0)/count);
            return {key:profile.name+'/'+opponent,...state};
        });
        const results={};
        const rows=key=>shards.filter(s=>s.key===key).flatMap(s=>s.games);
        for (const p of profiles) for (const opponent of ['random','tactical']) {
            const key=p.name+'/'+opponent;
            const reference=(p.reference??profiles[0].name)+'/'+opponent;
            results[key]={reference,...compare(rows(key),rows(reference))};
            console.log(key,results[key].score,results[key].approximate95);
        }
        await publish(path.join(dir,'report.json'),{id,format,profiles,seed,count,hashes,results,
            failures:shards.flatMap(s=>s.failures)});
        return results;
    } finally {await lock.release();}
}

async function main() {
    await evaluate(path.join(root,'run_0485_native'),path.resolve('build-local/imitation/resident.exe'),
        await leaders(),348500000,64,Date.now()+3600000);
}
if (require.main===module) main().catch(e=>{console.error(e);process.exitCode=1;});
module.exports={evaluate,leaders,verified,compare,format};
