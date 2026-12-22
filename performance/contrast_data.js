'use strict';

const fs=require('node:fs/promises');
const {models}=require('./search_data');
const {verified}=require('./native');
const {settings,start}=require('./forecast_player');
const {Field,decide}=require('./defense');
const {prior}=require('./rollout_world');
const {prepare,category}=require('./interventions');
const {screen}=require('./expanded_actions');
const {positions}=require('./strategy_samples');
const {Branches,select}=require('./live_search');
const {InvalidBranch}=require('./rollout_pair');
const {priority,panels,delta}=require('./action_signal');
const {assess}=require('./preference_data');
const {encoder}=require('./preference_features');
const {parallel,resources}=require('./scheduler');
const {digest,publish}=require('../tools/entity_trial');
const {hashFile}=require('../tools/tactical_teacher_smoke');
const {resume}=require('../tools/entity_scale');
const {acquireRunLock,inferenceSeed}=require('../tools/counterfactual_rollout');

const dir='models/diagnostics/run_0565_contrasts';
const file=(split,i)=>dir+'/'+split+'_'+i+'.json';
const targets={fit:[167,167,166],validation:[24,24,24],confirmation:[32,32,32]};
const kinds=['switch','targeting','attack','tera','protection','support'];
const mean=a=>a.reduce((n,v)=>n+v,0)/a.length;

function capture(agent) {
    let actions;
    const receive=agent.receive.bind(agent);
    agent.receive=async(...args)=>{
        const msg=await receive(...args);
        if (args[1]==='action') actions.set(msg.request_id,msg);
        return msg;
    };
    agent.audit=trace=>trace.map(e=>e.type==='event'?(e.line.startsWith('|t:|')?'|t:|':e.line):
        e.type==='request'?{...e.payload,probe:e.request_id}:e.command);
    return ()=>actions=new Map();
}

function interaction(x,view,command) {
    const us=view.request.side.pokemon.filter(p=>!p.condition.endsWith('fnt')).length;
    const late=Number(us<=2 || x.at(-4)<=2/6);
    const focus=x[5],tera=x[6],damage=x[7];
    // pair totals and differences followed by capped target pressure
    const survival=x[29],fast=x[35],ally=x[39],risk=x[25];
    const kind=category(view.request,command);
    return [...x,late*damage,late*tera,late*x[1],late*x[2],x[1]*risk,focus*fast,
        tera*survival,tera*fast,tera*risk,damage*survival,ally*damage,
        Number(kind==='support')*risk,Number(kind==='protection')*fast];
}

function candidate(view,msg,ctx,wanted) {
    const board=new Field();
    for (const line of view.log) board.event(line);
    const decision=decide(board,view.request,msg,ctx.data,'defense');
    if (!decision) return;
    const teacher=decision.index>=0?msg.options[decision.index].command:msg.command;
    const same=teacher===msg.command;
    const options=screen(view,msg,[msg.command,teacher],ctx.data,ctx.model,(ranked,picks,forecast)=>{
        const finish=prepare(view,ctx,same)(ranked,picks,forecast);
        return chosen=>{
            const tip=finish(chosen);
            const base=same?chosen[0]:chosen[select(chosen.slice(0,5).map(r=>r.score))];
            if (!tip) return;
            const other=chosen[tip.alternative];
            const alternatives=[...picks].filter(r=>r!==base && category(view.request,r.command,base.command)===wanted);
            const difficult=alternatives.sort((a,b)=>b.score-a.score)[0];
            const selected=difficult??other;
            return {base,selected,tip,challenge:selected===other};
        };
    });
    if (!options?.proposal) return;
    const {base,selected,tip,challenge}=options.proposal;
    const kind=category(view.request,selected.command,base.command);
    const pair=[base,selected];
    const encode=encoder(view);
    const actions=pair.map(r=>encode(r.command,r.x));
    return {view,commands:pair.map(r=>r.command),actions,enhanced:pair.map((r,i)=>interaction(actions[i],view,r.command)),
        kind,challenge,same,cost:base.score-selected.score,
        priority:Number(kind===wanted)*0.5+Number(challenge)*(Math.min(0.4,tip.spread)+0.15*Number(tip.override))};
}

function choose(trace,actions,ctx,wanted) {
    const positionsByValue=positions({trace}).filter(r=>r.view.request.active.length===2 &&
        r.view.request.active.every(m=>m?.moves?.length)).map(r=>({...r,value:priority(r,ctx.net)}));
    let best;
    for (const {view,value} of positionsByValue.sort((a,b)=>b.value-a.value).slice(0,5)) {
        const msg=actions.get(view.request.probe);
        delete view.request.probe;
        if (!msg) continue;
        const row=candidate(view,msg,ctx,wanted);
        if (!row) continue;
        const score=value+row.priority-Math.min(0.35,Math.abs(row.cost));
        if (!best || score>best.score) best={...row,score};
    }
    return best;
}

function evidence(group) {
    const d=group.map(r=>r.scores[1]-r.scores[0]);
    const gap=mean(d);
    const se=Math.sqrt(d.reduce((n,x)=>n+(x-gap)**2,0)/(d.length*(d.length-1)));
    return {gap,se,repeat:Math.abs(gap)>=Math.max(0.125,0.85*se)};
}

async function verify(ctx,row,seed,check) {
    const groups=[];
    async function append(n) {
        const result=await panels(ctx,row,seed,check,groups.length,n);
        if (result.reason) throw new InvalidBranch(result.reason);
        groups.push(...result.panels);
    }
    await append(1);
    const initial=evidence(groups[0]);
    if (!initial.repeat) return;
    await append(2);
    const repeat=mean(groups.slice(1).map(g=>delta(g)));
    if (initial.gap*repeat<=0 || Math.abs(repeat)<0.125) return;
    await append(1);
    const label=assess(groups);
    const {view,...input}=row;
    return {...input,key:digest(view),label,uncertainty:evidence(groups.slice(1,3).flat()).se,groups};
}

const matchedDir='models/diagnostics/run_0567_matched_contrasts';
const matchedTargets={validation:120,confirmation:192,add500:500,add1000:1000,add3000:3000};
function partition(split,i) {
    if (!Object.hasOwn(matchedTargets,split) || !Number.isInteger(i) || i<0 || i>2)
        throw Error('invalid matched partition');
    const goal=Math.floor((matchedTargets[split]+2-i)/3);
    const seed=567000000+Object.keys(matchedTargets).indexOf(split)*100000+i*10000;
    return {goal,seed,path:matchedDir+'/'+split+'_'+i+'.json'};
}

async function run(split,limit,matched=false,campaign) {
    if (!Object.hasOwn(campaign?.targets??(matched?matchedTargets:targets),split) || !Number.isInteger(limit) || limit<1 || limit>500)
        throw Error('expected split and up to five hundred games per lane');
    const gate=await verified('models/diagnostics/run_0564_intervention_benchmark/report.json');
    if (!gate.passed) throw Error('intervention gate failed');
    const destination=campaign?.destination??(matched?matchedDir:dir);
    await fs.mkdir(destination,{recursive:true});
    const lock=await acquireRunLock(destination);
    try {
        const parents=await models(),data=await settings(),pool=await prior();
        const {model}=await verified('models/diagnostics/run_0511_corrections/model2.json');
        const {net}=await verified(require('./strategy_value').output);
        const {model:preference}=await verified(require('./preference_trial').target+'/selection.json');
        const {bins:calibration}=await verified(require('./intervention_trial').output);
        const hashes=[...await require('./belief_audit').signature(),...await Promise.all([__filename,
            require.resolve('./action_signal'),require.resolve('./forecast_player'),require('./forecast_player').executable].map(hashFile))];
        if (campaign) hashes.push(campaign.id);
        const id=digest([gate.id,parents,data.id,pool.hash,model,net,preference,calibration,hashes]);
        const started=Date.now();
        const result=await parallel([0,1,2],3,await resources(require('./trial.json')),started+7000000,async(i,lane)=>{
            const {goal,seed,path}=campaign?campaign.lanes[i]:matched?partition(split,i):{goal:targets[split][i],
                seed:565000000+Object.keys(targets).indexOf(split)*100000+i*10000,path:file(split,i)};
            const state=await resume(path,digest([id,split,i]),{seed,source:id,next:0,rows:[],invalid:{},screened:0});
            const parent=parents[i],runner=new Branches(parent,data);
            const ctx={runner,pool,data,model,net,preference,calibration,integration:'agreement'};
            const agent=await start(parent,i===1?'raw':'defense',data);
            if (i===1) agent.send('defense');
            const reset=capture(agent);
            let other;
            try {
                other=await start(parent,i===2?'raw':'defense',data);
                const end=state.next+limit;
                while (state.next<end && state.rows.length<goal) {
                    await lane.check();
                    const n=state.next;
                    if (n>=4500) throw Error('seed partition exhausted');
                    const index=2*n+(n+i)%2;
                    const actions=reset();
                    const game=await agent.game(0,null,'native',seed,index,'historical',other);
                    const wanted=matched || split==='fit'?kinds[(n+i)%kinds.length]:null;
                    const row=choose(game.audit,actions,ctx,wanted);
                    if (row) {
                        state.screened++;
                        try {
                            const draw=campaign?campaign.draws[i][n]:inferenceSeed(seed+7000000,n,7);
                            const sample=await verify(ctx,row,draw,lane.check);
                            const team=digest(game.audit.find(e=>e.active).side.pokemon.map(p=>p.details).sort());
                            if (sample) state.rows.push({...sample,index,team});
                        } catch (error) {
                            if (!(error instanceof InvalidBranch)) throw error;
                            state.invalid[error.message]=(state.invalid[error.message]??0)+1;
                        }
                    }
                    state.next++;
                    if (state.next%5===0 || state.rows.length===goal || state.next===end) await publish(path,state);
                    if (state.next%100===0) console.log(split,i,state.rows.length,'of',goal,'games',state.next,Math.round((Date.now()-started)/1000)+'s');
                }
                return {games:state.next,verified:state.rows.length,goal,screened:state.screened,invalid:state.invalid};
            } finally {await Promise.all([agent.close(),other?.close(),runner.close()]);}
        });
        console.log(result);
    } finally {await lock.release();}
}
if (require.main===module) run(process.argv[2],Number(process.argv[3]),process.argv[4]==='matched').catch(e=>{console.error(e.stack.slice(0,900));process.exitCode=1;});
module.exports={run,partition,matchedTargets,targets,dir,file,evidence,interaction,choose};
