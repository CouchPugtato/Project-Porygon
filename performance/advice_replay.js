'use strict';

const fs=require('node:fs/promises');
const {verified}=require('./native');
const {setup,read,dir,folder,finalist}=require('./advice_trial');
const {Branches}=require('./live_search');
const {WeightedWorlds}=require('./weighted_worlds');
const {InvalidBranch}=require('./rollout_pair');
const {responses}=require('./strategy_leaf');
const {estimate}=require('./rollout_report');
const {resources,parallel}=require('./scheduler');
const {resume}=require('../tools/entity_scale');
const {digest,publish}=require('../tools/entity_trial');
const {freeze}=require('./matched_scale');
const {acquireRunLock,seedTuple,inferenceSeed}=require('../tools/counterfactual_rollout');

function summarize(samples) {
    const groups={};
    let invalid=0;
    for (const row of samples) {
        if (row.invalid) {invalid++;continue;}
        const {accepted,phase,kind,reason}=row.choice;
        for (const key of new Set(['all',accepted?'accepted':'rejected',reason,phase,kind,
            (accepted?'accepted ':'rejected ')+kind,(accepted?'accepted ':'rejected ')+phase])) {
            (groups[key]??=[]).push(row.gain);
        }
    }
    for (const [key,list] of Object.entries(groups)) {
        groups[key]={...estimate(list),helped:list.filter(x=>x>=0.125).length,hurt:list.filter(x=>x<=-0.125).length};
    }
    const a=groups.accepted;
    return {attempted:samples.length,invalid,groups,passed:!!a&&a.n>=32&&a.value>0&&a.helped>a.hurt&&
        invalid<=0.15*samples.length&&samples.length>=96};
}

async function replay(ctx,runner,game,index,check) {
    const {problem}=game;
    const choice=game.decisions.find(d=>d.index===problem.index);
    if (problem.commands[1]!==choice.proposed||problem.commands[0]!== (choice.accepted?choice.tactical:choice.played) ||
        problem.commands[0]===problem.commands[1]) throw Error('invalid replay contrast');
    const worlds=new WeightedWorlds(ctx.pool,seedTuple(57120,index,9));
    const stats=worlds.update(problem.view,performance.now()+1500);
    if (worlds.worlds.length!==8 || stats.effective<4) throw new InvalidBranch('weak evidence');
    const rows=[];
    for (const [j,world] of worlds.worlds.entries()) {
        await check();
        runner.response=responses(j);
        const seed=inferenceSeed(57121,index*8+j,2);
        const {reply,scores}=await runner.matched(world,problem,seed,Boolean(j%2),!j&&!index);
        if (!reply||scores.length!==2||scores.some(v=>![0,0.5,1].includes(v))) throw Error('incomplete pair');
        rows.push({seed,reply,scores,weight:world.weight});
    }
    return {choice,rows,gain:rows.reduce((s,r)=>s+r.weight*(r.scores[1]-r.scores[0]),0)};
}

async function main(arg) {
    const ctx=await setup();
    if (digest(await verified(dir+'/plan.json'))!==ctx.id) throw Error('replay protocol changed');
    const winner=arg==='winner';
    const source=winner?await finalist(ctx):await read(ctx,'screen','current',Number(arg));
    const path=dir+'/'+(winner?'winner':arg)+'_replay';
    await fs.mkdir(path,{recursive:true});
    const lock=await acquireRunLock(path);
    try {
        const jobs=[0,1,2].flatMap(i=>[0,1,2].map(b=>({i,b})));
        const groups=await parallel(jobs,2,await resources(require('./trial.json')),Date.now()+7000000,async({i,b},lane)=>{
            const data=await verified(folder('screen',source.mode,source.size)+'/'+i+'.json');
            if (data.id!==digest([source.id,'screen',source.size,i])||data.games.length!==60)
                throw Error('mismatched replay source');
            const file=path+'/'+i+'_'+b+'.json';
            const block=await resume(file,digest([source.id,digest(data),b]),{samples:[]});
            const runner=new Branches(ctx.parents[i],ctx.data);
            try {
                const games=data.games.slice(20*b,20*b+20);
                for (let n=block.samples.length;n<games.length;n++) {
                    const index=i*60+b*20+n;
                    try {
                        if (!games[n].problem) block.samples.push(null);
                        else block.samples.push(await replay(ctx,runner,games[n],index,lane.check));
                    } catch (error) {
                        if (!(error instanceof InvalidBranch)) throw error;
                        block.samples.push({invalid:error.message});
                    }
                    await publish(file,block);
                }
                return block.samples;
            } finally {await runner.close();}
        });
        const report={source:source.id,...summarize(groups.flat().filter(Boolean))};
        await freeze(path+'/report.json',report);
        console.log(arg,report.attempted,report.invalid,report.groups.accepted,report.groups.rejected,report.passed);
    } finally {await lock.release();}
}
if (require.main===module) main(process.argv[2]).catch(e=>{console.error(e.stack);process.exitCode=1;});
module.exports={summarize};

