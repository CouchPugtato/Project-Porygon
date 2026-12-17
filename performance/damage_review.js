'use strict';

const {Dex}=require('../external/pokemon-showdown/dist/sim');
const {Evidence,estimate}=require('./forecast');
const {hit}=require('./defense');
const {verified}=require('./native');
const {root}=require('./search_data');
const {publish}=require('../tools/entity_trial');

// compare visible single hits before residual effects and cap at remaining health
function review(trace) {
    const board=new Evidence(),errors=[];
    let pending;
    for (const event of trace) {
        if (typeof event!=='string') {
            pending=null;
            if (!event.active) continue;
            const [own]=board.view(event);
            for (const [i,m] of own.active.entries()) {
                const row=event.side.pokemon[i];
                Object.assign(board.sides[event.side.id].active[i],{item:row.item,ability:row.ability,
                    stats:m.stats,max:m.max,types:m.types});
            }
            continue;
        }
        if (!event.startsWith('|')) continue;
        const [,kind,user='',detail='',target='']=event.split('|');
        if (kind==='move') {
            pending=null;
            const m=Dex.moves.get(detail);
            const team=board.sides[target.slice(0,2)];
            const u=board.sides[user.slice(0,2)]?.active[Number(user[2]==='b')];
            const t=team?.active[Number(target[2]==='b')];
            if (u && t?.hp && m.basePower && !m.multihit && !m.target.startsWith('allAdjacent') &&
                target.slice(0,2)!==user.slice(0,2)) {
                const expected=fn=>Math.min(t.hp,0.925*fn(board,u,t,m,team));
                pending={target,hp:t.hp,base:expected(hit),next:expected(estimate)};
            }
        } else if (kind==='-damage' && pending?.target===user && !event.includes('[from]')) {
            const [hp,max]=detail.split(' ')[0].split('/').map(Number);
            const actual=pending.hp-(hp?hp/max:0);
            if (actual>0) errors.push([Math.abs(pending.base-actual),Math.abs(pending.next-actual)]);
            pending=null;
        } else if (['-crit','-miss','-immune','switch','turn','upkeep','-fail'].includes(kind)) pending=null;
        board.event(event);
    }
    return errors;
}

async function main() {
    const errors=[];
    for (let lane=0;lane<3;lane++) for (const block of [6,7]) {
        const data=await verified(root+'/'+(491000000+lane*100000+block*1000)+'.json');
        for (const g of data.games) errors.push(...review(g.trace));
    }
    const mean=i=>errors.reduce((n,x)=>n+x[i],0)/errors.length;
    const result={hits:errors.length,base:mean(0),forecast:mean(1)};
    if (!Number.isFinite(result.base+result.forecast)) throw Error('invalid damage estimate');
    console.log(result);
    await publish('models/diagnostics/run_0502_damage_review.json',result);
}
if (require.main===module) main().catch(e=>{console.error(e);process.exitCode=1;});
module.exports={review};
