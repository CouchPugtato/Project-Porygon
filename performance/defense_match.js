'use strict';

const fs=require('node:fs/promises');
const {Resident,teacher}=require('./resident');
const {SearchPlayer}=require('./search_match');
const {Field,decide}=require('./defense');
const {models}=require('./search_data');
const {file}=require('./response_fit');
const {file:valueFile}=require('./search_value');
const {verified,compare}=require('./native');
const {headToHead}=require('./native_audit');
const {parallel,resources}=require('./scheduler');
const {hashFile}=require('../tools/tactical_teacher_smoke');
const {acquireRunLock}=require('../tools/counterfactual_rollout');
const {resume}=require('../tools/entity_scale');
const {digest,publish}=require('../tools/entity_trial');

const executable='build-local/defense/resident.exe';

class Defender extends Resident {
    player(slot,...args) {
        const agent=super.player(slot,...args);
        const board=new Field();
        const stats=this.stats={searched:0,attack:0,shield:0,switch:0,nodes:0};
        let request;
        return {...agent,send:payload=>{
            if (payload.type==='event') board.event(payload.line);
            if (payload.type==='request') request=payload.payload;
            agent.send(payload);
        },nextMessage:async type=>{
            const msg=await agent.nextMessage(type);
            if (type!=='action') return msg;
            const decision=decide(board,request,msg,this.data,this.mode);
            if (!decision) return msg;
            stats.searched++;
            stats.nodes+=decision.worlds*decision.candidates;
            if (decision.index<0) return msg;
            stats[decision.kind]++;
            this.send(['pick',slot,msg.request_id,decision.index].join(' '));
            return {...msg,...msg.options[decision.index]};
        }};
    }
}

async function start(model,mode,data) {
    const Player=mode==='base'?Resident:mode==='old'?SearchPlayer:Defender;
    const agent=new Player(model,1,'cpu',null,{executable,mixInference:true});
    await agent.receive(-1,'ready');
    Object.assign(agent,{data,mode,weights:data.weights});
    if (mode!=='base') agent.send(mode==='old'?'search':'defense');
    return agent;
}

const variants=['attack','defense','learned','full'];
const screen='models/diagnostics/run_0498_defense/report.json';

function eligible(report,direct) {
    return report.tactical.games===384 && report.tactical.approximate95[0]>0 &&
        report.tactical.score>=0.5 && report.random.games===384 && report.random.score>=0.8 &&
        report.random.gain>=-0.04 && direct.games===384 && direct.approximate95[0]>0.5;
}

async function run(stage) {
    const [id,count]=({smoke:[497,2],screen:[498,32],confirm:[499,128]})[stage]??[];
    if (!id) throw Error('expected smoke screen or confirm');
    const dir='models/diagnostics/run_0'+id+'_defense';
    const confirm=stage==='confirm';
    const pick=confirm?(await verified(screen)).selected:null;
    if (confirm && !variants.includes(pick)) throw Error('no candidate');
    await fs.mkdir(dir,{recursive:true});
    const lock=await acquireRunLock(dir);
    try {
        const data={...await verified(file),weights:(await verified(valueFile)).weights};
        const hashes=await Promise.all([executable,teacher,'build-fresh/showdown_client.exe',__filename,file,valueFile,
            ...['./defense','./response_fit','./position','./turn_search','./search_match','./search_value','./resident',
                '../tools/tactical_teacher_smoke','../tools/counterfactual_rollout','../external/pokemon-showdown/dist/sim'].map(x=>require.resolve(x))].map(hashFile));
        const jobs=[];
        const profiles=['base','old',...confirm?[pick]:variants];
        const opponents=confirm?['tactical','random','historical']:['tactical'];
        const checkpoints=await models();
        for (const opponent of opponents) for (const [i,model] of checkpoints.entries())
            for (const mode of opponent==='historical'?[pick]:profiles)
                jobs.push({opponent,model,mode,i,seed:id*1000000+i*100000+(opponent==='historical'?50000:0)});
        const results=await parallel(jobs,4,await resources(require('./trial.json')),Date.now()+7200000,async(job,lane)=>{
            const {model,seed,opponent,mode,i}=job;
            const name=dir+'/'+opponent+'_'+seed+'_'+mode+'.json';
            const state=await resume(name,digest([job,hashes,count]),{...job,games:[]});
            if (state.games.length===count) return state;
            const workers=[await start(model,mode,data)];
            const direct=opponent==='historical';
            try {
                if (direct) workers.push(await start(model,'base',data));
                for (let n=state.games.length;n<count;n++) {
                    await lane.check();
                    const index=direct?Math.floor(n/2):n,reverse=direct?n%2:0;
                    const game=await workers[reverse].game(0,null,'native',seed,index,opponent,workers[1-reverse]);
                    const score=(1+game.result.reward*(reverse?-1:1))/2;
                    state.games.push({seed,index,model:model.seed,score,lane:i,reverse,confirmed:game.choice_rejections.length,
                        decisions:game.decisions,disclosures:game.choice_rejections.map(r=>r.classification),...workers[0].stats});
                    if ((n+1)%8===0 || n+1===count) await publish(name,state);
                }
                console.log(opponent,seed,mode,state.games.reduce((n,g)=>n+g.score,0),state.games.reduce((n,g)=>n+(g.shield??0)+(g.switch??0),0));
                return state;
            } finally {await Promise.all(workers.map(w=>w.close()));}
        });
        const report={};
        for (const opponent of opponents) {
            const rows=mode=>results.filter(r=>r.opponent===opponent && r.mode===mode).flatMap(r=>r.games);
            if (opponent==='historical') {report.direct=headToHead(rows(pick));continue;}
            report[opponent]={};
            for (const mode of profiles) {
                const games=rows(mode);
                const total=k=>games.reduce((n,g)=>n+(g[k]??0),0);
                const result=report[opponent][mode]={...compare(games,rows('base')),vsOld:compare(games,rows('old')),
                    shield:total('shield'),switch:total('switch'),attack:total('attack'),nodes:total('nodes')};
                console.log(opponent,mode,result.score,result.approximate95,result.shield,result.switch);
            }
        }
        const selected=pick??variants.slice().sort((a,b)=>report.tactical[b].score-report.tactical[a].score)[0];
        const trainingEligible=confirm && eligible({tactical:report.tactical[pick],random:report.random[pick]},report.direct);
        console.log({selected,trainingEligible,direct:report.direct});
        await publish(dir+'/report.json',{stage,hashes,report,selected,trainingEligible});
    } finally {await lock.release();}
}
if (require.main===module) run(process.argv[2]).catch(e=>{console.error(e);process.exitCode=1;});
module.exports={eligible,Defender};
