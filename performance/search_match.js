'use strict';

const fs=require('node:fs/promises');
const {Resident,teacher}=require('./resident');
const {Board}=require('./position');
const {choose}=require('./turn_search');
const {models}=require('./search_data');
const {file}=require('./search_value');
const {verified,compare}=require('./native');
const {parallel,resources}=require('./scheduler');
const {hashFile}=require('../tools/tactical_teacher_smoke');
const {acquireRunLock}=require('../tools/counterfactual_rollout');
const {resume}=require('../tools/entity_scale');
const {digest,publish}=require('../tools/entity_trial');

const executable='build-local/search/resident.exe';

class SearchPlayer extends Resident {
    player(slot,...args) {
        const agent=super.player(slot,...args);
        const board=new Board();
        const stats=this.stats={searched:0,changed:0,nodes:0};
        let request;
        return {...agent,send:payload=>{
            if (payload.type==='event') board.event(payload.line);
            if (payload.type==='request') request=payload.payload;
            agent.send(payload);
        },nextMessage:async type=>{
            const msg=await agent.nextMessage(type);
            if (type!=='action') return msg;
            const decision=choose(board,request,msg,this.weights);
            if (!decision) return msg;
            stats.searched++;
            stats.nodes+=decision.worlds*decision.candidates;
            if (decision.index<0) return msg;
            stats.changed++;
            this.send(['pick',slot,msg.request_id,decision.index].join(' '));
            return {...msg,...msg.options[decision.index]};
        }};
    }
}

async function run(stage) {
    const [id,count]=({smoke:[493,2],screen:[494,64],confirm:[495,128]})[stage]??[];
    if (!id) throw Error('expected smoke screen or confirm');
    const dir='models/diagnostics/run_0'+id+'_turn_search';
    await fs.mkdir(dir,{recursive:true});
    const lock=await acquireRunLock(dir);
    try {
        const {weights}=await verified(file);
        const hashes=await Promise.all([executable,teacher,'build-fresh/showdown_client.exe',__filename,file,
            ...['./position','./turn_search','./search_value','./resident','../tools/tactical_teacher_smoke',
                '../tools/counterfactual_rollout','../external/pokemon-showdown/dist/sim'].map(x=>require.resolve(x))].map(hashFile));
        const jobs=[];
        for (const opponent of ['tactical','random']) for (const [i,model] of (await models()).entries())
            for (const search of [false,true]) jobs.push({opponent,model,seed:id*1000000+i*100000,search});
        const results=await parallel(jobs,4,await resources(require('./trial.json')),Date.now()+7200000,async(job,lane)=>{
            const {model,seed,opponent,search}=job;
            const name=dir+'/'+opponent+'_'+seed+'_'+Number(search)+'.json';
            const state=await resume(name,digest([job,hashes,count]),{...job,games:[]});
            if (state.games.length===count) return state;
            const Player=search?SearchPlayer:Resident;
            const agent=new Player(model,1,'cpu',null,{executable,mixInference:true});
            try {
                await agent.receive(-1,'ready');
                if (search) {agent.weights=weights;agent.send('search');}
                for (let index=state.games.length;index<count;index++) {
                    await lane.check();
                    const game=await agent.game(0,null,'native',seed,index,opponent);
                    state.games.push({seed,index,model:model.seed,score:(game.result.reward+1)/2,
                        decisions:game.decisions,disclosures:game.choice_rejections.map(r=>r.classification),...agent.stats});
                    if ((index+1)%8===0 || index+1===count) await publish(name,state);
                }
                console.log(opponent,seed,search,state.games.reduce((n,g)=>n+g.score,0),state.games.reduce((n,g)=>n+(g.changed??0),0));
                return state;
            } finally {await agent.close();}
        });
        const report={};
        for (const opponent of ['tactical','random']) {
            const rows=flag=>results.filter(r=>r.opponent===opponent && r.search===flag).flatMap(r=>r.games);
            const base=rows(false),search=rows(true);
            const total=k=>search.reduce((n,g)=>n+g[k],0);
            report[opponent]={base:compare(base,base).score,...compare(search,base),
                searched:total('searched'),changed:total('changed'),nodes:total('nodes')};
        }
        console.log(report);
        await publish(dir+'/report.json',{stage,hashes,report});
    } finally {await lock.release();}
}
if (require.main===module) run(process.argv[2]).catch(e=>{console.error(e);process.exitCode=1;});
module.exports={SearchPlayer,executable};
