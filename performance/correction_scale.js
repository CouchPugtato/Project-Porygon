'use strict';

const {root,executable,replay}=require('./correction_data');
const {verified}=require('./native');
const {settings,start}=require('./forecast_player');
const {Resident}=require('./resident');
const {accepted}=require('./demonstrations');
const {opening}=require('./native_examples');
const {dir}=require('./soft_examples');
const {profile}=require('./correction_trial');
const {train,review}=require('./correction_model');
const {parallel,resources}=require('./scheduler');
const {hashFile}=require('../tools/tactical_teacher_smoke');
const {acquireRunLock}=require('../tools/counterfactual_rollout');
const {digest,publish}=require('../tools/entity_trial');
const {resume}=require('../tools/entity_scale');
const {trial}=require('./paired_trial');

async function main() {
    const screen=await verified(root+'/screen.json');
    if (!screen.ranked[0].advance) throw Error('positive scaling trend required');
    const {id,parents}=await verified(root+'/data.json');
    const data=await settings();
    const limits=await resources(require('./trial.json')),deadline=Date.now()+7200000;
    const held=new Set(),rows=[],test=[];
    let decisions=0;
    for (let block=0;block<=10;block++) for (let i=0;i<3;i++) {
        const raw=await verified(dir+'/block_'+block+'_'+i+'.json');
        const saved=await verified(root+'/block_'+block+'_'+i+'.json');
        (block?rows:test).push(...saved.rows);
        for (const game of raw.games) {
            if (block) decisions+=game.decisions;
            else held.add(game.leads);
        }
    }
    const key=digest([id,data.id,await hashFile(__filename),await hashFile(executable),screen.profile]);
    const lock=await acquireRunLock(root);
    try {
        for (let block=0;decisions<25000;block++) {
            if (block>=48) throw Error('collection budget exhausted');
            const chunks=await parallel(parents,3,limits,deadline,async(model,lane)=>{
                const seed=513000000+block*10000+lane.index*1000;
                const name=root+'/scale_'+block+'_'+lane.index+'.json';
                const state=await resume(name,digest([key,seed]),{games:[],next:0});
                if (state.games.length===16) return state;
                if (await hashFile(model.checkpoint)!==model.sha256) throw Error('changed teacher');
                const teacher=await start(model,'defense',data,true);
                const worker=new Resident(model,1,'cpu',null,{executable});
                try {
                    await worker.receive(-1,'ready');
                    worker.send('residual');
                    while (state.games.length<16) {
                        await lane.check();
                        if (state.next>=40) throw Error('too many rejected battles');
                        const index=2*state.next+state.next%2;
                        state.next++;
                        const game=await teacher.game(0,null,'native',seed,index,'tactical');
                        if (game.choice_rejections.length) continue;
                        const sample=accepted(teacher.lines);
                        const leads=opening(sample.text);
                        if (held.has(leads)) continue;
                        const inputs=await replay(worker,{...sample,seed,index,labels:teacher.labels},data,false);
                        state.games.push({seed,index,leads,decisions:sample.decisions,inputs});
                        if (state.games.length%8===0) await publish(name,state);
                    }
                    return state;
                } finally {await Promise.all([teacher.close(),worker.close()]);}
            });
            for (const chunk of chunks) for (const game of chunk.games) {
                decisions+=game.decisions;
                rows.push(...game.inputs);
            }
            console.log('decisions',decisions,'eligible',rows.length);
        }
        const model=train(rows);
        const metrics={decisions,count:rows.length,gated:review(model,test,true),ungated:review(model,test,false)};
        await publish(root+'/model25k.json',{id,model,metrics,key});
        const large=await profile(parents,'25k',screen.profile.correction.gated);
        const report=await trial(514,{parent:{models:parents,mode:'raw'},pilot:screen.profile,large},[],64);
        const improved=report['large/tactical'].score>report['pilot/tactical'].score &&
            report['large/random'].gain>=-0.04;
        await publish(root+'/scale.json',{report,metrics,improved,profile:improved?large:screen.profile});
        console.log({metrics,improved});
    } finally {await lock.release();}
}
if (require.main===module) main().catch(e=>{console.error(e);process.exitCode=1;});
