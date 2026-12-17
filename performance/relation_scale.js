'use strict';

const {Resident}=require('./resident');
const {settings,start}=require('./forecast_player');
const {root,executable,extract,load,save}=require('./relation_data');
const {dir}=require('./soft_examples');
const {verified}=require('./native');
const {accepted}=require('./demonstrations');
const {opening}=require('./native_examples');
const {resources,parallel}=require('./scheduler');
const {hashFile}=require('../tools/tactical_teacher_smoke');
const {acquireRunLock}=require('../tools/counterfactual_rollout');
const {digest,read}=require('../tools/entity_trial');
const {fit}=require('./relation_fit');

async function main(stage) {
    const bounds={medium:[11,20,'screen'],large:[21,43,'medium']}[stage];
    if (!bounds) throw Error('expected medium or large');
    const [first,last,required]=bounds;
    const gate=await verified(root+'/'+required+'.json');
    if (!gate.advance) throw Error('scaling gate closed');
    const source=await verified(root+'/data.json'),data=await settings();
    const held=new Set();
    for (let i=0;i<3;i++) {
        const val=await verified(dir+'/block_0_'+i+'.json');
        for (const game of val.games) held.add(game.leads);
    }
    const id=digest([source.id,data.id,gate,await hashFile(__filename),await hashFile(executable)]);
    const lock=await acquireRunLock(root);
    try {
        await parallel(source.parents,3,await resources(require('./trial.json')),Date.now()+7200000,async(model,lane)=>{
            if (model.sha256!==await hashFile(model.checkpoint)) throw Error('changed teacher');
            const teacher=await start(model,'defense',data,true);
            const worker=new Resident(model,1,'cpu',null,{executable});
            try {
                await worker.receive(-1,'ready');
                worker.send('relations');
                for (let b=first;b<=last;b++) {
                    const seed=521000000+b*10000+lane.index*1000;
                    const key=digest([id,seed]),path=root+'/'+b+'_'+lane.index+'.json';
                    if (await read(path)) {
                        if ((await verified(path)).key!==key) throw Error('changed scaling run');
                        await load(b,lane.index);
                        continue;
                    }
                    const rows=[];
                    let count=0,done=0;
                    for (let n=0;done<16;n++) {
                        if (n>=40) throw Error('insufficient valid demonstrations');
                        await lane.check();
                        const index=2*n+n%2;
                        const result=await teacher.game(0,null,'native',seed,index,'tactical');
                        if (result.choice_rejections.length) continue;
                        const sample=accepted(teacher.lines);
                        if (held.has(opening(sample.text))) continue;
                        rows.push(...await extract(worker,{...sample,seed,index,labels:teacher.labels},lane.index));
                        count+=sample.decisions;
                        done++;
                    }
                    await save(b,lane.index,key,rows,count);
                    console.log('block',b,'of',last,'lane',lane.index,'decisions',count);
                }
            } finally {await Promise.all([worker.close(),teacher.close()]);}
        });
    } finally {await lock.release();}
    await fit(last);
}
if (require.main===module) main(process.argv[2]).catch(e=>{console.error(e);process.exitCode=1;});
