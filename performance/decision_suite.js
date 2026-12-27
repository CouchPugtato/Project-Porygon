'use strict';

const {Defender}=require('./defense_match');
const {start}=require('./live_search');
const forecast=require('./forecast_player');
const {inferenceSeed}=require('../tools/counterfactual_rollout');
const {headToHead}=require('./native_audit');
const {pairedEvidence}=require('./live_trial');
const {policy}=require('./advice_policy');
const {protocol}=require('./decision_audit');
const {estimate}=require('./rollout_report');

const opponents=[...protocol.benchmark,'attack'];
const assignments=[...opponents,'run_0563'];
const sizes={screen:408,confirm:2400,field:204};

function schedule(stage,opponent,attempt=0,base=580000000) {
    if (!Number.isSafeInteger(base)||base<0||base>2000000000) throw Error('invalid seed base');
    if (!Object.hasOwn(sizes,stage)||!assignments.includes(opponent)||!Number.isInteger(attempt)||attempt<0||attempt>2)
        throw Error('invalid experiment assignment');
    if (stage!=='field'&&opponent!=='champion') throw Error('direct comparison requires the incumbent');
    const direct=!['random','tactical'].includes(opponent);
    const offset=Object.keys(sizes).indexOf(stage)*10000000+assignments.indexOf(opponent)*1000000;
    return Array.from({length:sizes[stage]},(_,n)=>{
        const lane=n%3;
        const local=Math.floor(n/3);
        const index=direct?Math.floor(local/2):local;
        const pair=Math.floor(index/2);
        // common development teams and separate confirmation draws for each approach
        const seed=base+offset+lane*10000+(stage==='screen'?0:attempt*100000);
        return {lane,index,reverse:direct&&local%2===1,seed,model:pair%5,
            search:inferenceSeed(seed,pair,4),opponent};
    });
}

async function opponentFor(ctx,name,lane,config) {
    const model=ctx.parents[lane];
    if (!assignments.includes(name)) throw Error('unknown opponent');
    if (name==='random'||name==='tactical') return null;
    if (name==='champion'||name==='challenger572'||name==='run_0563') return start(model,ctx.data,ctx.pool,ctx.model,config);
    if (name==='attack') {
        const agent=new Defender(model,1,'cpu',null,{executable:forecast.executable,mixInference:true});
        await agent.receive(-1,'ready');
        Object.assign(agent,{mode:'attack',data:ctx.data});
        agent.send('defense');
        return agent;
    }
    return forecast.start(model,name,ctx.data);
}

function configure(ctx,config,draw) {
    config.seed=draw.search;
    if (draw.opponent==='challenger572') {
        config.preference=ctx.selection.candidates.find(c=>c.size===1000).models[draw.model];
        config.advice=policy('learned',ctx.scales[1000][draw.model]);
    }
}

function evaluate(games,stage,opponent,attempt=0,base) {
    const expected=schedule(stage,opponent,attempt,base);
    if (games.length!==expected.length||games.some((r,i)=>!Object.keys(expected[i]).every(k=>expected[i][k]===r[k])||
        ![0,0.5,1].includes(r.score)||!Number.isInteger(r.confirmed)||r.confirmed<0))
        throw Error('invalid or incomplete assignments');
    if (['random','tactical'].includes(opponent)) {
        const pairs=Object.values(Object.groupBy(games,g=>g.lane+'/'+Math.floor(g.index/2)));
        return {games:games.length,...estimate(pairs.map(([a,b])=>(a.score+b.score)/2))};
    }
    const stats=headToHead(games);
    const paired=pairedEvidence(games);
    return {...stats,paired,clearedDirect:stage==='confirm'&&stats.score>=0.53&&stats.approximate95[0]>0.5&&
        paired.twoSided<0.05/3};
}

module.exports={schedule,opponents,opponentFor,configure,evaluate};
