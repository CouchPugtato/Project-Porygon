'use strict';

const fs=require('node:fs/promises');
const {verified}=require('./native');
const {models}=require('./search_data');
const {root,seedFor}=require('./strategy_data');
const {Encoder,positions}=require('./strategy_samples');
const {value,output}=require('./strategy_value');
const {Field,decide}=require('./defense');
const {prior}=require('./rollout_world');
const {WeightedWorlds}=require('./weighted_worlds');
const {settings}=require('./forecast_player');
const {responses}=require('./strategy_leaf');
const {screen,canonical}=require('./expanded_actions');
const {Rollouts,InvalidBranch}=require('./rollout_pair');
const {agreement,estimate}=require('./rollout_report');
const {parallel,resources}=require('./scheduler');
const {resume}=require('../tools/entity_scale');
const {digest,publish}=require('../tools/entity_trial');
const {hashFile}=require('../tools/tactical_teacher_smoke');
const {acquireRunLock,inferenceSeed,seedTuple}=require('../tools/counterfactual_rollout');

const dir='models/diagnostics/run_0547_action_signal';
const plan={seed:54701,positions:256,worlds:8,minimumDecisive:96,minimumAgreement:0.65};
const path=i=>dir+'/position_'+i+'.json';

function priority(row,net) {
    const p=value(net,row);
    // close games with knockout threats on either side
    return 1-2*Math.abs(p-0.5)+0.15*Math.min(2,row.x[11]+row.x[21]);
}

function candidates(view,msg,data,model) {
    const board=new Field();
    for (const line of view.log) board.event(line);
    const decision=decide(board,view.request,msg,data,'defense');
    if (!(decision?.index>=0)) return null;
    const teacher=msg.options[decision.index].command;
    if (teacher===msg.command) return null;
    const options=screen(view,msg,[msg.command,teacher],data,model);
    if (!options) return null;
    const ranked=options.scores.map((_,i)=>i).sort((a,b)=>options.scores[b]-options.scores[a]);
    const top=ranked[0];
    const alternative=ranked.find(i=>i!==top && i<2 && canonical(options.commands[i])!==canonical(options.commands[top]));
    if (alternative===undefined) return null;
    const indices=[top,alternative];
    const gap=options.scores[top]-options.scores[alternative];
    const select=values=>indices.map(i=>values[i]);
    return {commands:select(options.commands),features:select(options.x),kinds:select(options.kinds),
        tacticalGap:gap,teacher,policy:msg.command};
}

async function choosePosition(game,ctx) {
    let best;
    const choices=positions(game).filter(r=>r.view.request.active.length===2 &&
        r.view.request.active.every(m=>m?.moves?.length)).map(row=>({...row,priority:priority(row,ctx.net)}));
    choices.sort((a,b)=>b.priority-a.priority);
    for (const row of choices.slice(0,6)) {
        const msg=await ctx.encoder.read(row.view);
        const candidate=candidates(row.view,msg,ctx.data,ctx.model);
        if (!candidate) continue;
        const rank=row.priority-Math.min(0.5,2*candidate.tacticalGap);
        if (!best || rank>best.rank) best={...candidate,rank,view:row.view,x:row.x,embedding:msg.embedding};
    }
    return best;
}

async function panels(ctx,row,seed,check,start=0,count=2) {
    const results=[];
    for (let p=start;p<start+count;p++) {
        const beliefs=new WeightedWorlds(ctx.pool,seedTuple(seed,p,13));
        const stats=beliefs.update(row.view,performance.now()+1000);
        if (beliefs.worlds.length!==plan.worlds || stats.effective<4) return {reason:'insufficient evidence'};
        const panel=[];
        for (const [i,world] of beliefs.worlds.entries()) {
            await check();
            ctx.runner.response=responses(i);
            const chance=inferenceSeed(seed,p*plan.worlds+i,7);
            const r=await ctx.runner.matched(world,row,chance,Boolean((i+p)%2),i===0 && p===0);
            panel.push({seed:chance,world:world.key,weight:world.weight,reply:r.reply,scores:r.scores});
        }
        results.push(panel);
    }
    return {panels:results};
}

function delta(panel,weighted=false) {
    if (panel.length!==plan.worlds) throw Error('incomplete preference group');
    let sum=0,total=0;
    for (const r of panel) {
        if (r.scores.length!==2 || !r.scores.every(s=>[0,0.5,1].includes(s)) ||
            !Number.isFinite(r.weight) || r.weight<=0 || !r.reply) throw Error('invalid paired outcome');
        const w=weighted?r.weight:1;
        sum+=w*(r.scores[1]-r.scores[0]);
        total+=w;
    }
    return sum/total;
}

function reliability(rows,weighted=false) {
    const pairs=rows.map(r=>{
        const seeds=r.panels.flat().map(x=>x.seed);
        if (r.panels.length!==2 || new Set(seeds).size!==2*plan.worlds) throw Error('reused simulation seed');
        return {panels:r.panels.map(panel=>delta(panel,weighted))};
    });
    const report=agreement(pairs);
    const {signs,association}=report;
    // independent repeat labels with the same latent preference probability
    const ceiling=signs?.rate>=0.5?(1+Math.sqrt(2*signs.rate-1))/2:null;
    const transfer=estimate(pairs.map(({panels:[a,b]})=>Math.sign(a)*b));
    const passed=Boolean(signs && signs.n>=plan.minimumDecisive && signs.rate>=plan.minimumAgreement &&
        signs.interval[0]>0.5 && association.oneSidedP<0.05);
    return {...report,transfer,ceiling,passed};
}

function summarize(states) {
    const rows=states.flatMap(s=>s.rows);
    if (rows.length!==plan.positions || new Set(rows.map(r=>r.team)).size!==rows.length ||
        new Set(rows.map(r=>r.key)).size!==rows.length) throw Error('incomplete or duplicate positions');
    const primary=reliability(rows);
    return {plan,primary,weighted:reliability(rows,true),passed:primary.passed,
        attempted:states.reduce((n,s)=>n+s.next,0),rejected:states.map(s=>s.rejected),
        pairs:rows.length*2*plan.worlds,turns:estimate(rows.map(r=>r.turn)),
        changed:rows.flatMap(r=>r.panels.flat()).filter(r=>r.scores[0]!==r.scores[1]).length};
}

async function collect() {
    await fs.mkdir(dir,{recursive:true});
    const lock=await acquireRunLock(dir);
    try {
        const parents=await models(),pool=await prior(),data=await settings();
        const {model}=await verified('models/diagnostics/run_0511_corrections/model2.json');
        const {net}=await verified(output);
        const manifest=await verified(root+'/manifest.json');
        const hashes=await Promise.all([__filename,'build-local/live-expanded/resident.exe',...['./strategy_samples',
            './weighted_worlds','./observed_board','./expanded_actions','./rollout_pair','./strategy_leaf',
            './strategy_features','./strategy_value','./rollout_report','../external/pokemon-showdown/dist/sim/battle'].map(f=>require.resolve(f))].map(hashFile));
        const id=digest([hashes,plan,parents,data.id,pool.hash,manifest,net,model]);
        const start=Date.now();
        const jobs=Array.from({length:16},(_,i)=>i);
        let completed=0;
        const states=await parallel(jobs,2,await resources(require('./trial.json')),start+7200000,async(i,lane)=>{
            const parent=parents[i%3],seed=seedFor(i%3,Math.floor(i/3));
            const file=path(i);
            const state=await resume(file,digest([id,i]),{rows:[],next:0,rejected:{}});
            const count=plan.positions/jobs.length;
            completed+=state.rows.length;
            if (state.rows.length===count) return state;
            const source=root+'/'+seed+'.json';
            const meta=manifest.sources.find(s=>s.seed===seed);
            if (meta?.split!=='fit'||await hashFile(source)!==meta.hash) throw Error('unexpected source battle split');
            const {games}=await verified(source);
            const encoder=new Encoder(parent),runner=new Rollouts(parent,data);
            const ctx={pool,data,model,net,encoder,runner};
            const reject=reason=>state.rejected[reason]=(state.rejected[reason]??0)+1;
            try {
                await encoder.start();
                while (state.rows.length<count && state.next<games.length) {
                    await lane.check();
                    const game=games[state.next++];
                    const row=await choosePosition(game,ctx);
                    if (!row) {reject('no disagreement');continue;}
                    const chance=inferenceSeed(plan.seed,i*1000+game.index,3);
                    let result;
                    try {result=await panels(ctx,row,chance,lane.check);}
                    catch (e) {
                        if (!(e instanceof InvalidBranch)) throw e;
                        reject(e.message);
                        continue;
                    }
                    if (result.reason) {reject(result.reason);continue;}
                    const {view,...input}=row;
                    const team=digest(view.request.side.pokemon.map(p=>p.ident).sort());
                    state.rows.push({...input,seed,index:game.index,team,turn:view.turn,key:digest(view),panels:result.panels});
                    await publish(file,state);
                    completed++;
                    if (completed%8===0) {
                        const seconds=(Date.now()-start)/1000;
                        console.log('action signal',completed,'of',plan.positions,Math.round(seconds)+'s','eta',
                            Math.round(seconds*(plan.positions-completed)/completed)+'s');
                    }
                }
                if (state.rows.length!==count) throw Error('insufficient eligible positions in block '+i);
                return state;
            } finally {await Promise.all([encoder.close(),runner.close()]);}
        });
        const report=summarize(states);
        await publish(dir+'/report.json',{id,...report});
        console.log(JSON.stringify(report,null,2));
    } finally {await lock.release();}
}
if (require.main===module) collect().catch(e=>{console.error(e.stack.slice(0,950));process.exitCode=1;});
module.exports={dir,plan,path,priority,candidates,choosePosition,panels,delta,reliability,summarize};

