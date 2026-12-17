'use strict';

const fs=require('node:fs/promises');
const {models}=require('./search_data');
const {verified,compare}=require('./native');
const {headToHead}=require('./native_audit');
const {parallel,resources}=require('./scheduler');
const {hashFile}=require('../tools/tactical_teacher_smoke');
const {acquireRunLock}=require('../tools/counterfactual_rollout');
const {resume}=require('../tools/entity_scale');
const {digest,publish}=require('../tools/entity_trial');
const {settings,start}=require('./forecast_player');

async function trial(id,profiles,duels,count,opponents=['tactical','random']) {
    if (count%4 || count<4 || count>256) throw Error('invalid pair budget');
    const dir='models/diagnostics/run_'+String(id).padStart(4,'0')+'_paired';
    const data=await settings();
    const signature=digest([data.id,profiles,duels,count,opponents,await hashFile(__filename)]);
    const jobs=[];
    for (const profile of Object.values(profiles)) for (const m of profile.models)
        if (await hashFile(m.checkpoint)!==m.sha256) throw Error('changed model');
    for (const [a,b] of duels) for (let i=0;i<3;i++) jobs.push({a,b,i,direct:true});
    for (const b of opponents) for (let i=0;i<3;i++)
        for (const a of Object.keys(profiles)) jobs.push({a,b,i,direct:false});
    await fs.mkdir(dir,{recursive:true});
    const lock=await acquireRunLock(dir);
    try {
        const results=await parallel(jobs,4,await resources(require('./trial.json')),Date.now()+7200000,async(job,lane)=>{
            const {a,b,i,direct}=job;
            const file=dir+'/'+a+'_'+b+'_'+i+'.json';
            const state=await resume(file,digest([signature,job]),{...job,games:[]});
            if (state.games.length===count) return state;
            const seed=id*1000000+i*100000+(direct?50000:0);
            const player=k=>{
                const profile=profiles[k];
                if (profile.relation) return require('./relation_player').startRelation(profile,i,data);
                if (profile.correction) return require('./correction_player').startCorrection(profile,i,data);
                return start(profile.models[i],profile.mode,data);
            };
            const workers=[await player(a)];
            try {
                if (direct) workers.push(await player(b));
                for (let n=state.games.length;n<count;n++) {
                    await lane.check();
                    const index=direct?Math.floor(n/2):n,reverse=direct?n%2:0;
                    const game=await workers[reverse].game(0,null,'native',seed,index,direct?'historical':b,workers[1-reverse]);
                    const score=(1+game.result.reward*(reverse?-1:1))/2;
                    state.games.push({seed,index,model:profiles[a].models[i].seed,score,lane:i,reverse,
                        confirmed:game.choice_rejections.length,decisions:game.decisions,
                        disclosures:game.choice_rejections.map(r=>r.classification),...workers[0].stats});
                    if ((n+1)%8===0 || n+1===count) await publish(file,state);
                }
                console.log(a,b,i,state.games.reduce((n,g)=>n+g.score,0),'/'+count);
                return state;
            } finally {await Promise.all(workers.map(w=>w.close()));}
        });
        const rows=(a,b)=>results.filter(j=>j.a===a&&j.b===b).flatMap(j=>j.games);
        const report={};
        for (const [a,b] of duels) report[a+'/'+b]=headToHead(rows(a,b));
        for (const b of opponents) for (const a of Object.keys(profiles)) {
            const games=rows(a,b);
            const total=k=>games.reduce((s,g)=>s+(g[k]??0),0);
            report[a+'/'+b]={...compare(games,rows(Object.keys(profiles)[0],b)),
                changed:total('changed'),support:total('support'),replacement:total('replacement')};
        }
        await publish(dir+'/report.json',{signature,profiles,report,teacherId:data.id});
        for (const [k,v] of Object.entries(report)) console.log(k,v.score,v.approximate95);
        return report;
    } finally {await lock.release();}
}

async function main() {
    const parents=await models();
    const profiles={defense:{models:parents,mode:'defense'},forecast:{models:parents,mode:'forecast'}};
    const smoke=process.argv[2]==='smoke';
    await trial(smoke?502:503,profiles,smoke?[]:[['forecast','defense']],smoke?4:64);
}
if (require.main===module) main().catch(e=>{console.error(e);process.exitCode=1;});
module.exports={trial};
