'use strict';

const fs=require('node:fs/promises');
const os=require('node:os');
const {root,collect}=require('./decision_audit');
const {inputs}=require('./curve_live');
const {verified}=require('./native');
const {freeze}=require('./matched_scale');
const {WeightedWorlds}=require('./weighted_worlds');
const {validate}=require('./belief_audit');
const {parallel,resources}=require('./scheduler');
const {digest,publish}=require('../tools/entity_trial');
const {acquireRunLock,seedTuple}=require('../tools/counterfactual_rollout');

const collection='models/diagnostics/run_0575_rebuild_verified';
const dir='models/diagnostics/run_0575_rebuild_final';

async function checkPosition(pool,row,check) {
    if (row.invalid) return {reason:row.invalid};
    const {view,seed,commands,phase}=row;
    for (let group=0;group<4;group++) {
        await check();
        const beliefs=new WeightedWorlds(pool,seedTuple(seed,group,8));
        const stats=beliefs.update(view,performance.now()+2000);
        if (beliefs.worlds.length!==8||stats.effective<4)
            return {phase,reason:Object.keys(stats.reasons).at(-1)??'low effective count'};
        // one playable projection from each independent sample
        validate(view,beliefs.worlds[group],commands[0]);
    }
    return {phase,reason:'passed'};
}

async function run(stage) {
    if (!['saved','fresh'].includes(stage)) throw Error('unknown reconstruction stage');
    const fresh=stage==='fresh',count=fresh?500:1000;
    const ctx=await inputs(true);
    const pool={...ctx.pool,rebuild:true};
    const archived=fresh&&await fs.stat(collection+'/fresh.json').catch(e=>{if (e.code!=='ENOENT') throw e;});
    const source=fresh?(archived?await verified(collection+'/fresh.json'):{id:ctx.id}):await verified(root+'/protocol.json');
    const id=digest([ctx.id,stage,source.id,await fs.readFile(__filename,'utf8'),await fs.readFile(require.resolve('./decision_audit'),'utf8')]);
    await fs.mkdir(dir,{recursive:true});
    const lock=await acquireRunLock(dir);
    try {
        const start=Date.now();
        let done=0;
        const jobs=Array.from({length:Math.ceil(count/5)},(_,k)=>k);
        const rows=await parallel(jobs,fresh?2:1,await resources(require('./trial.json')),start+6900000,async(k,lane)=>{
            const check=async()=>{
                await lane.check();
                if (os.freemem()<4*1024**3) throw Error('memory reserve exhausted');
            };
            const block=[];
            for (let j=k*5;j<k*5+5;j++) {
                const i=fresh?10000+j:j;
                const file=dir+'/'+i+'.json';
                let saved;
                if (await fs.stat(file).catch(e=>{if (e.code!=='ENOENT') throw e;})) saved=await verified(file);
                if (!saved) {
                    const entry=fresh&&!archived?{id:ctx.id,i,position:await collect(ctx,i,check)}:
                        await verified(fresh?collection+'/'+i+'.json':root+'/'+i+'_position.json');
                    if (entry.i!==i||entry.id!==source.id) throw Error('wrong position collection');
                    const position=fresh?entry.position:entry.result;
                    if (archived && digest(position)!==entry.source) throw Error('changed fresh position');
                    const result=await checkPosition(pool,position,check);
                    const prior=await checkPosition(ctx.pool,position,check);
                    saved={id,i,result,prior,source:digest(position)};
                    if (fresh&&!archived) saved.position=position;
                    await publish(file,saved);
                }
                if (saved.id!==id||saved.i!==i) throw Error('reconstruction source mismatch');
                block.push({result:saved.result,prior:saved.prior});
                if (++done%50===0) console.log(stage,done,count,Math.round((Date.now()-start)/1000)+'s');
            }
            return block;
        });
        const all=rows.flat();
        const counts=key=>Object.fromEntries(Object.entries(Object.groupBy(all,key)).map(([k,v])=>[k,v.length]));
        const report={id,stage,count,context:ctx.id,source:source.id,reasons:counts(r=>r.result.reason),prior:counts(r=>r.prior.reason),
            regressed:all.filter(r=>r.prior.reason==='passed'&&r.result.reason!=='passed').length,
            passed:counts(r=>r.result.reason==='passed'?r.result.phase:'failed')};
        await freeze(dir+'/'+stage+'.json',report);
        console.log(report);
    } finally {await lock.release();}
}
if (require.main===module) run(process.argv[2]).catch(e=>{console.error(e.stack.slice(0,1200));process.exitCode=1;});
module.exports={checkPosition,dir,collection};
