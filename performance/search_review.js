'use strict';

const {Dex}=require('../external/pokemon-showdown/dist/sim');
const {Board,features}=require('./position');
const {damage}=require('./turn_search');
const {predict,file}=require('./search_value');
const {root}=require('./search_data');
const {verified}=require('./native');
const {publish}=require('../tools/entity_trial');

// mark positions for review without assuming an alternative would have won
function flags(view,request,command,events) {
    const deaths=events.filter(x=>x.startsWith('|faint|')).map(x=>x.split('|')[2].slice(0,3));
    const id=request.side.id;
    const parts=command.replace(/^\/choose /,'').split(/,\s*/);
    const result=new Set();
    for (const [i,user] of view[0].active.entries()) {
        if (!user.hp || !request.active[i]?.moves) continue;
        const moves=request.active[i].moves.filter(m=>!m.disabled).map(m=>Dex.moves.get(m.id));
        const fainted=deaths.includes(id+(i?'b':'a'));
        if (fainted && !deaths.some(x=>!x.startsWith(id))) result.add('untradedLoss');
        const selected=parts[i]?.match(/^move (\d+)/);
        const choice=selected?request.active[i].moves[Number(selected[1])-1]?.id:null;
        if (fainted && choice && choice!=='protect' && moves.some(m=>m.id==='protect'))
            result.add('protectAvailable');
        if (!deaths.some(x=>!x.startsWith(id)) && moves.some(m=>m.target==='normal' && m.accuracy===100 &&
            view[1].active.some(target=>target.hp && damage(user,target,m)*0.85>=target.hp)))
            result.add('possibleMissedKnockout');
    }
    return [...result];
}

function analyze(game,weights) {
    const board=new Board(),rows=[];
    const {trace,score}=game;
    for (const [i,event] of trace.entries()) {
        if (typeof event==='string') {board.event(event);continue;}
        if (!event.active) continue;
        const view=board.view(event);
        const events=[];
        for (let j=i+2;j<trace.length && typeof trace[j]==='string';j++) events.push(trace[j]);
        const p=predict(weights,features(view));
        rows.push({turn:board.turn,command:trace[i+1],p,flags:flags(view,event,trace[i+1],events)});
    }
    for (const [i,row] of rows.entries()) row.drop=row.p-(rows[i+1]?.p??score);
    return {index:game.index,score,firstBelow35:rows.find(row=>row.p<0.35)?.turn??null,
        worst:rows.reduce((a,b)=>a.drop>b.drop?a:b),rows};
}

function gate({tactical,random}) {
    return tactical.games===384 && random.games===384 && tactical.score>=0.5 &&
        tactical.approximate95?.[0]>0 && random.score>=0.8 && random.gain>=-0.04;
}

async function main() {
    const {weights}=await verified(file);
    const games=[];
    for (let lane=0;lane<3;lane++) for (const block of [6,7]) {
        const seed=491000000+lane*100000+block*1000;
        const data=await verified(root+'/'+seed+'.json');
        for (const game of data.games) games.push({seed,...analyze(game,weights)});
    }
    const losses=games.filter(g=>g.score===0);
    const byTurn={},flags={};
    for (const g of losses) {
        const t=g.firstBelow35;
        const phase=t===null?'never':t<=3?'opening':t<=7?'middle':'late';
        byTurn[phase]=(byTurn[phase]??0)+1;
        for (const flag of g.worst.flags) flags[flag]=(flags[flag]??0)+1;
    }
    const summary={games:games.length,losses:losses.length,firstBelow35:byTurn,worstTurnFlags:flags};
    console.log(summary);
    await publish('models/diagnostics/run_0492_holdout_review.json',{summary,games});
    if (process.argv[2]==='confirm') {
        const confirmation=await verified('models/diagnostics/run_0495_turn_search/report.json');
        if (confirmation.stage!=='confirm') throw Error('wrong confirmation');
        console.log({trainingEligible:gate(confirmation.report)});
    }
}
if (require.main===module) main().catch(e=>{console.error(e);process.exitCode=1;});
module.exports={analyze,gate};
