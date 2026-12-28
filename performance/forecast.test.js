'use strict';

const test=require('node:test');
const assert=require('node:assert/strict');
const {Dex}=require('../external/pokemon-showdown/dist/sim');
const {Evidence,estimate,replace,simulate}=require('./forecast');
const {targets}=require('./soft_examples');

function setup() {
    const board=new Evidence();
    for (const [id,name] of [['p1a','Pikachu'],['p1b','Arcanine'],['p2a','Gyarados'],['p2b','Golem']])
        board.event('|switch|'+id+': '+name+'|'+name+', L80|100/100');
    board.event('|turn|1');
    return board;
}

test('damage respects immunity items and the number of spread targets',()=>{
    const board=setup(),user=board.sides.p1.active[0],target=board.sides.p2.active[0];
    const calc=id=>estimate(board,user,target,Dex.moves.get(id),board.sides.p2);
    const base=calc('thunderbolt');
    assert.ok(base>0);
    target.ability='voltabsorb';
    assert.equal(calc('thunderbolt'),0);
    target.ability='';
    target.item='assaultvest';
    assert.equal(calc('thunderbolt'),base/1.5);
    const spread=calc('discharge');
    assert.equal(estimate(board,user,target,Dex.moves.get('discharge'),board.sides.p2,1),spread/0.75);
});

test('entry hazards affect the replacement without mutating its bench record',()=>{
    const board=setup(),team=board.sides.p1,incomingPokemon=board.sides.p2.active[0];
    team.screens.add('stealthrock');
    replace(team,0,incomingPokemon);
    assert.equal(team.active[0].hp,0.75);
    assert.equal(incomingPokemon.hp,1);
    replace(team,0,{...incomingPokemon,item:'heavydutyboots'});
    assert.equal(team.active[0].hp,1);
});

test('follow me redirects single attacks away from a fragile partner',()=>{
    const board=setup(),view=[board.sides.p1,board.sides.p2];
    const ctx={board,view,weights:[Array(11).fill(0)]};
    const response=[{move:Dex.moves.get('waterfall'),j:1},null];
    const world={response,depth:1,draws:Array.from({length:4},()=>[0.8,0.5,0.5])};
    view[0].active[1].hp=0.01;
    assert.equal(simulate(ctx,{actions:[null,null]},world).loss[1],1);
    const redirect={move:Dex.moves.get('followme'),support:true};
    assert.equal(simulate(ctx,{actions:[redirect,null]},world).loss[1],0);
    assert.equal(view[0].active[1].hp,0.01);
});

test('soft labels prioritize overrides and retain the accepted command',()=>{
    const command='/choose move 1 1, move 1 2';
    const chosen={request_id:8,command,action:0,action2:0,rank:0.7};
    const original='/choose switch 3, move 1 2';
    const label={request:8,original,changed:true,candidates:[{command:original,action:10,action2:0,rank:0.65},chosen]};
    const [head,firstTarget,secondTarget]=targets(label,chosen,4).trim().split('\n');
    assert.equal(head,'4 3 2');
    assert.ok(firstTarget.endsWith(' 0 14 '+command));
    assert.ok(parseFloat(firstTarget)>0.6);
    assert.ok(Math.abs(parseFloat(firstTarget)+parseFloat(secondTarget)-1)<1e-9);
    assert.throws(()=>targets({...label,request:3},chosen,4),/misaligned/);
});

test('recording search preserves previous defensive decisions',{skip:process.env.PORYGON_SEARCH_INTEGRATION!=='1'},async()=>{
    const {settings,start}=require('./forecast_player');
    const {verified}=require('./native');
    const data=await settings();
    for (const seed of [497000000,497100000,497200000]) {
        const previous=await verified('models/diagnostics/run_0497_defense/tactical_'+seed+'_defense.json');
        const player=await start(previous.model,'defense',data,true);
        try {
            for (const row of previous.games) {
                const game=await player.game(0,null,'native',seed,row.index,'tactical');
                assert.equal(game.decisions,row.decisions);
                assert.equal((game.result.reward+1)/2,row.score);
                assert.equal(player.stats.searched,row.searched);
                assert.equal(player.stats.changed,row.attack+row.shield+row.switch);
            }
        } finally {await player.close();}
    }
});
