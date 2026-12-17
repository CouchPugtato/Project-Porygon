'use strict';

const path=require('node:path');
const fs=require('node:fs/promises');
const {promisify}=require('node:util');
const exec=promisify(require('node:child_process').execFile);
const {acquireRunLock}=require('../tools/counterfactual_rollout');
const {hashFile}=require('../tools/tactical_teacher_smoke');
const {read,digest,publish}=require('../tools/entity_trial');
const {dir:source}=require('./native_examples');
const {root}=require('./decisions');
const {verified,evaluate,leaders}=require('./native');
const {resources,parallel}=require('./scheduler');

const trainer=path.resolve('build-local/action-tests/entity_imitation.exe');
const executable=path.resolve('build-local/native/resident.exe');
const dir=path.join(root,'run_0487_native_fit');

async function dataset(folder,name) {
    const info=await verified(path.join(folder,name+'.json'));
    const file=path.join(folder,name+'.jsonl');
    if (info.split!==name || await hashFile(file)!==info.sha256) throw Error('changed dataset '+name);
    return {...info,file};
}

async function fit(parent,folder,train,validation,mode,deadline) {
    await fs.mkdir(folder,{recursive:true});
    const prefix=path.join(folder,String(parent.seed));
    const contract=digest([parent,train,validation,mode,await hashFile(trainer)]);
    if (await hashFile(parent.checkpoint)!==parent.sha256) throw Error('changed parent');
    if (await read(prefix+'.json')) {
        const cached=await verified(prefix+'.json');
        if (cached.model.contract!==contract || cached.model.sha256!==await hashFile(cached.model.checkpoint))
            throw Error('incompatible fit');
        return cached;
    }
    const checkpoint=prefix+'.bin';
    const {stdout}=await exec(trainer,[parent.checkpoint,parent.contract,train.file,validation.file,checkpoint,
        contract,mode],{windowsHide:true,timeout:Math.max(1,Math.min(1200000,deadline-Date.now()))});
    const rows=stdout.trim().split(/\r?\n/).map(line=>JSON.parse(line));
    const best=rows.pop();
    const selected=rows.find(r=>r.split==='validation' && r.epoch===best.best_epoch);
    if (!selected || selected.nll>rows[0].nll || rows.some(row=>{
        const expected=row.split==='train'?train:validation;
        return row.games!==expected.count || row.labels!==expected.decisions || !Number.isFinite(row.nll);
    })) throw Error('invalid training report');
    const model={...parent,profile:mode,contract,checkpoint,sha256:await hashFile(checkpoint)};
    const initial=mode==='field'?{...model,profile:'mechanics',checkpoint:checkpoint+'.initial',
        sha256:await hashFile(checkpoint+'.initial')}:null;
    const state={parent,model,initial,train,validation,rows,best,selected};
    await publish(prefix+'.json',state);
    console.log(mode,parent.seed,selected.epoch,selected.nll,selected.full_turn_accuracy);
    return state;
}

function select(results,profiles) {
    const score=p=>results[p.name+'/tactical'].score;
    const random=p=>results[p.name+'/random'].score;
    const baseline=profiles[0];
    // selection only with independent confirmation required for promotion
    return profiles.slice(1).reduce((best,p)=>{
        if (random(p)<Math.max(0.8,random(baseline)-0.04) || score(p)<=score(best)) return best;
        return p;
    },baseline);
}

// the resident protocol numbers the second action within its own slot
function flatLabels(text) {
    return text.trim().split('\n').map(line=>{
        const row=JSON.parse(line);
        if (row.type==='decision_accepted' && row.action2>=0) {
            if (row.action2>=14) throw Error('unexpected resident action');
            row.action2+=14;
        }
        return JSON.stringify(row)+'\n';
    }).join('');
}

async function main() {
    const deadline=Date.now()+7200000;
    const validation=await dataset(source,'validation');
    const train=await dataset(source,'train');
    const hard=await dataset(source,'hard');
    const alt=await dataset(source,'alternate');
    if (![train,hard,alt].every(d=>d.id===validation.id)) throw Error('different collection identities');
    const limits=await resources(require('./trial.json'));
    const parent=(await leaders()).find(p=>p.name==='imitationPpo');
    delete parent.reference;
    await fs.mkdir(dir,{recursive:true});
    const lock=await acquireRunLock(dir);
    try {
        const fitGroup=(models,name,data,mode)=>parallel(models,2,limits,deadline,
            m=>fit(m,path.join(dir,name),data,validation,mode,deadline));
        const field=await fitGroup(parent.models,'field',train,'field');
        const mixed=path.join(dir,'mixed.jsonl');
        await fs.writeFile(mixed,await fs.readFile(hard.file,'utf8')+flatLabels(await fs.readFile(alt.file,'utf8')));
        const harder={file:mixed,sha256:await hashFile(mixed),count:hard.count+alt.count,decisions:hard.decisions+alt.decisions};
        const advanced=await fitGroup(field.map(f=>f.model),'hard',harder,'field');
        const tuned=await fitGroup(advanced.map(f=>f.model),'tune',hard,'tune');
        const profiles=[parent,{name:'mechanics',models:field.map(f=>f.initial),temperature:1},
            ...[field,advanced,tuned].map((rows,i)=>({name:['field','hard','tune'][i],
                models:rows.map(f=>f.model),temperature:1}))];
        const results=await evaluate(path.join(dir,'screen'),executable,profiles,348700000,64,deadline);
        const candidate=select(results,profiles);
        await publish(path.join(dir,'selection.json'),{profiles,results,candidate});
        console.log('selected',candidate.name);
    } finally {await lock.release();}
}

if(require.main===module) main().catch(e=>{console.error(e);process.exitCode=1;});
module.exports={flatLabels,fit,dataset,dir,select,executable};

