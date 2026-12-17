'use strict';

const fs=require('node:fs/promises');
const {models}=require('./search_data');
const {verified}=require('./native');
const {settings,start}=require('./forecast_player');
const {parallel,resources}=require('./scheduler');
const {accepted}=require('./demonstrations');
const {opening}=require('./native_examples');
const {flatLabels}=require('./native_fit');
const {hashFile}=require('../tools/tactical_teacher_smoke');
const {acquireRunLock}=require('../tools/counterfactual_rollout');
const {resume}=require('../tools/entity_scale');
const {digest,publish}=require('../tools/entity_trial');

const dir='models/diagnostics/run_0504_soft_examples';

function targets(label,chosen,index) {
    if (label.request!==chosen.request_id || label.changed!==(chosen.command!==label.original))
        throw Error('misaligned search decision');
    const other=label.candidates.filter(r=>r.command!==chosen.command).sort((a,b)=>b.rank-a.rank).slice(0,2);
    const accepted=label.candidates.find(r=>r.command===chosen.command);
    if (label.candidates.length && !accepted) throw Error('missing accepted command');
    const rows=[accepted??{...chosen,rank:0},...other];
    const peak=Math.max(...rows.map(r=>r.rank));
    const mass=rows.map(r=>Math.exp((r.rank-peak)/0.06));
    const total=mass.reduce((a,b)=>a+b);
    return index+' '+(label.changed?3:1)+' '+rows.length+'\n'+rows.map((r,i)=>{
        const weight=0.4*mass[i]/total+(i===0?0.6:0);
        return [weight,r.action,r.action2<0?-1:r.action2+14,r.command].join(' ')+'\n';
    }).join('');
}

async function writeSet(name,games) {
    let index=0,changed=0,soft=0;
    const text=[],labels=[];
    for (const g of games) {
        const actions=g.text.trim().split('\n').map(line=>JSON.parse(line)).filter(m=>m.type==='decision_accepted');
        if (actions.length!==g.labels.length) throw Error('incomplete search labels');
        for (const [i,row] of g.labels.entries()) {
            labels.push(targets(row,actions[i],index++));
            changed+=Number(row.changed);
            soft+=Number(row.candidates.length>1);
        }
        text.push(flatLabels(g.text));
    }
    const file=dir+'/'+name+'.jsonl',target=dir+'/'+name+'.targets';
    await fs.writeFile(file,text.join(''));
    await fs.writeFile(target,labels.join(''));
    const info={name,file,target,count:games.length,decisions:index,changed,soft,
        sha256:await hashFile(file),targetHash:await hashFile(target)};
    await publish(dir+'/'+name+'.json',info);
    console.log(name,index,changed,soft);
    return info;
}

async function collect() {
    const data=await settings();
    const comparison=await verified('models/diagnostics/run_0503_paired/report.json');
    const original=await verified('models/diagnostics/run_0499_defense/report.json');
    if (!original.trainingEligible || comparison.teacherId!==data.id) throw Error('unverified teacher');
    const report=comparison.report;
    const mode=report['forecast/defense'].approximate95[0]>0.5 && report['forecast/tactical'].gain>=-0.04 &&
        report['forecast/random'].gain>=-0.04?'forecast':'defense';
    const parents=await models();
    const limits=await resources(require('./trial.json')),deadline=Date.now()+7200000;
    const id=digest([data.id,mode,parents,await hashFile(__filename)]);
    await fs.mkdir(dir,{recursive:true});
    const lock=await acquireRunLock(dir);
    const held=new Set();
    try {
        const stage=process.argv[2]??'pilot';
        if (!['pilot','scale','large'].includes(stage)) throw Error('invalid collection stage');
        if (stage!=='pilot') {
            const gate=await verified(dir+'/'+(stage==='scale'?'pilot':'scale')+'_trend.json');
            if (!gate.advance || gate.id!==id) throw Error('positive battle trend required');
        }
        const blocks={pilot:10,scale:44,large:86}[stage];
        for (let block=0;block<=blocks;block++) {
            const shards=await parallel(parents,3,limits,deadline,async(model,lane)=>{
                const seed=504000000+block*10000+lane.index*1000;
                const name=dir+'/block_'+block+'_'+lane.index+'.json';
                const state=await resume(name,digest([id,seed]),{games:[],next:0});
                if (state.games.length===16) return state.games;
                const agent=await start(model,mode,data,true);
                try {
                    while (state.games.length<16) {
                        await lane.check();
                        if (state.next>=40) throw Error('not enough eligible games');
                        const index=2*state.next+state.next%2;
                        const game=await agent.game(0,null,'native',seed,index,'tactical');
                        state.next++;
                        if (game.choice_rejections.length) continue;
                        const sample=accepted(agent.lines);
                        const leads=opening(sample.text);
                        if (held.has(leads)) continue;
                        state.games.push({...sample,leads,seed,index,outcome:game.result.result,labels:agent.labels});
                        if (state.games.length%8===0) await publish(name,state);
                    }
                    return state.games;
                } finally {await agent.close();}
            });
            const games=shards.flat();
            if (!block) for (const g of games) held.add(g.leads);
            else if (games.some(g=>held.has(g.leads))) throw Error('validation leak');
            await writeSet(block?'part'+block:'validation',games);
        }
        await publish(dir+'/'+stage+'.json',{id,mode,blocks});
    } finally {await lock.release();}
}

if (require.main===module) collect().catch(e=>{console.error(e);process.exitCode=1;});
module.exports={dir,targets,writeSet};
