'use strict';

const {load,root,executable}=require('./relation_data');
const {verified}=require('./native');
const {train}=require('./relation_model');
const {hashFile}=require('../tools/tactical_teacher_smoke');
const {digest,publish,read}=require('../tools/entity_trial');
const {resources,parallel}=require('./scheduler');
const {acquireRunLock}=require('../tools/counterfactual_rollout');

async function identity() {
    return digest(await Promise.all([__filename,require.resolve('./relation_model'),require.resolve('./relations'),
        require.resolve('./correction_features'),require.resolve('./defense'),executable].map(hashFile)));
}

async function fit(limit=10) {
    const source=await verified(root+'/data.json');
    const lock=await acquireRunLock(root);
    const limits=await resources(require('./trial.json'));
    const version=await identity();
    const validation=[],rows=[];
    let decisions=0;
    try {
        for (let b=0;b<=limit;b++) {
            for (let i=0;i<3;i++) {
                const part=await load(b,i);
                for (const row of part) {
                    delete row.layers;
                    (b?rows:validation).push(row);
                }
                if (b) decisions+=(await verified(root+'/'+b+'_'+i+'.json')).count;
            }
            if (![2,5,10,limit].includes(b)) continue;
            const variants=b===10?['full','plain','mechanics','noaux']:['full'];
            await parallel(variants,1,limits,Date.now()+3600000,async variant=>{
                const file=root+'/'+variant+b+'.json';
                const id=digest([version,source.id,variant,b,decisions,rows.length]);
                if (await read(file)) {
                    if ((await verified(file)).id!==id) throw Error('incompatible training run');
                    return;
                }
                const result=train(rows,validation,variant);
                const score=result.curve[result.epoch];
                await publish(file,{id,version,variant,b,decisions,...result});
                console.log(variant,decisions,result.epoch,score);
            });
        }
    } finally {await lock.release();}
}
if (require.main===module) fit().catch(e=>{console.error(e);process.exitCode=1;});
module.exports={fit,identity};
