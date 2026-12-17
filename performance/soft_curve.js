'use strict';

const fs=require('node:fs/promises');
const {promisify}=require('node:util');
const exec=promisify(require('node:child_process').execFile);
const {models}=require('./search_data');
const {verified}=require('./native');
const {parallel,resources}=require('./scheduler');
const {hashFile}=require('../tools/tactical_teacher_smoke');
const {acquireRunLock}=require('../tools/counterfactual_rollout');
const {digest,publish,read}=require('../tools/entity_trial');
const {trial}=require('./paired_trial');
const {dir}=require('./soft_examples');
const trainer='build-local/distill/entity_distill.exe';

async function part(name) {
    const info=await verified(dir+'/'+name+'.json');
    if (info.sha256!==await hashFile(info.file) || info.targetHash!==await hashFile(info.target))
        throw Error('changed dataset '+name);
    return info;
}

async function combine(first,last) {
    const prefix=dir+'/set'+first+'_'+last;
    const file=prefix+'.jsonl',target=prefix+'.targets';
    let decisions=0;
    await fs.writeFile(file,'');
    await fs.writeFile(target,'');
    for (let i=first;i<=last;i++) {
        const data=await part('part'+i);
        const lines=(await fs.readFile(data.target,'utf8')).trim().split('\n');
        for (let j=0;j<lines.length;) {
            const [index,weight,n]=lines[j].split(' ').map(Number);
            if (!Number.isInteger(index)||![1,2,3].includes(n)) throw Error('bad target header');
            lines[j]=[decisions++,weight,n].join(' ');
            j+=n+1;
        }
        await fs.appendFile(file,await fs.readFile(data.file));
        await fs.appendFile(target,lines.join('\n')+'\n');
    }
    if (decisions>16384) throw Error('split oversized training shard');
    return {file,target,decisions,sha256:await hashFile(file),targetHash:await hashFile(target)};
}

async function fit(parent,mode,data,validation,deadline) {
    const prefix=data.file+'.'+mode+'.'+parent.seed;
    const checkpoint=prefix+'.bin';
    const contract=digest([parent,mode,data,validation,await hashFile(trainer)]);
    if (await read(prefix+'.json')) {
        const cached=await verified(prefix+'.json');
        if (cached.model.contract!==contract || cached.model.sha256!==await hashFile(checkpoint)) throw Error('stale fit');
        return cached.model;
    }
    const {stdout}=await exec(trainer,[parent.checkpoint,parent.contract,data.file,validation.file,
        data.target,checkpoint,contract,mode],{windowsHide:true,env:{...process.env,OMP_NUM_THREADS:'1'},
        timeout:Math.max(1,Math.min(1800000,deadline-Date.now()))});
    const rows=stdout.trim().split(/\r?\n/).map(line=>JSON.parse(line));
    const {best,training_labels}=rows.pop();
    if (training_labels!==data.decisions || rows.length!==4 || !rows[best] ||
        rows.some(r=>!Number.isFinite(r.nll+r.accuracy)||r.labels!==validation.decisions||r.nll<rows[best].nll))
        throw Error('invalid validation choice');
    const model={...parent,profile:mode,contract,checkpoint,sha256:await hashFile(checkpoint)};
    await publish(prefix+'.json',{model,rows,best,parent,data,validation});
    console.log(data.decisions,mode,parent.seed,best,rows[best].nll,rows[best].accuracy);
    return model;
}

function trend(report,small,large) {
    const tactical=report[large+'/tactical'],random=report[large+'/random'];
    const extra=tactical.score-report[small+'/tactical'].score;
    return {extra,advance:extra>=0.02 && tactical.gain>=0.03 && random.gain>=-0.04};
}

async function main(stage) {
    const id={pilot:505,scale:506,large:507}[stage];
    if (!id) throw Error('invalid curve stage');
    const source=await verified(dir+'/'+stage+'.json');
    const lock=await acquireRunLock(dir);
    try {
        const deadline=Date.now()+7200000;
        const validation=await part('validation');
        const profiles={parent:{models:await models(),mode:'raw'}};
        const limits=await resources(require('./trial.json'));
        const previous=stage==='pilot'?null:await verified(dir+'/'+(stage==='scale'?'pilot':'scale')+'_trend.json');
        if (previous && (!previous.advance || previous.id!==source.id)) throw Error('failed scaling gate');
        const modes=previous?[previous.mode]:['frozen','full'];
        if (previous) profiles[previous.selected]=previous.profile;
        const segments=previous?[[previous.blocks+1,source.blocks]]:[[1,2],[1,10]];
        for (const [first,last] of segments) {
            let parents=previous?previous.profile.models:profiles.parent.models;
            for (let i=first;i<=last;i+=16) {
                const end=Math.min(i+15,last);
                const data=await combine(i,end);
                for (const mode of modes) {
                    const trained=await parallel(parents,2,limits,deadline,parent=>fit(parent,mode,data,validation,deadline));
                    if (end===last) profiles[mode+end]={models:trained,mode:'raw'};
                    if (previous) parents=trained;
                }
            }
        }
        const report=await trial(id,profiles,[],48);
        const ranked=modes.map(mode=>{
            const selected=mode+source.blocks;
            return {mode,selected,profile:profiles[selected],...trend(report,previous?.selected??mode+'2',selected)};
        }).sort((a,b)=>Number(b.advance)-Number(a.advance)||report[b.selected+'/tactical'].score-report[a.selected+'/tactical'].score);
        const result={...source,...ranked[0],ranked,report};
        await publish(dir+'/'+stage+'_trend.json',result);
        console.log(result.selected,result.extra,result.advance);
    } finally {await lock.release();}
}
if (require.main===module) main(process.argv[2]??'pilot').catch(e=>{console.error(e);process.exitCode=1;});
module.exports={trend,combine,fit,part};
