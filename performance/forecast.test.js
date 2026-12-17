'use strict';

const test=require('node:test');
const assert=require('node:assert/strict');
const {Dex}=require('../external/pokemon-showdown/dist/sim');
const {Evidence,estimate,replace,simulate}=require('./forecast');
const {targets}=require('./soft_examples');
const {trend}=require('./soft_curve');
const {verdict}=require('./student_check');

function setup() {
    const b=new Evidence();
    for (const [id,name] of [['p1a','Pikachu'],['p1b','Arcanine'],['p2a','Gyarados'],['p2b','Golem']])
        b.event('|switch|'+id+': '+name+'|'+name+', L80|100/100');
    b.event('|turn|1');
    return b;
}

test('damage respects immunity items and the number of spread targets',()=>{
    const b=setup(),user=b.sides.p1.active[0],target=b.sides.p2.active[0];
    const calc=id=>estimate(b,user,target,Dex.moves.get(id),b.sides.p2);
    const base=calc('thunderbolt');
    assert.ok(base>0);
    target.ability='voltabsorb';
    assert.equal(calc('thunderbolt'),0);
    target.ability='';
    target.item='assaultvest';
    assert.equal(calc('thunderbolt'),base/1.5);
    const spread=calc('discharge');
    assert.equal(estimate(b,user,target,Dex.moves.get('discharge'),b.sides.p2,1),spread/0.75);
});

test('entry hazards affect the replacement without mutating its bench record',()=>{
    const b=setup(),team=b.sides.p1,m=b.sides.p2.active[0];
    team.screens.add('stealthrock');
    replace(team,0,m);
    assert.equal(team.active[0].hp,0.75);
    assert.equal(m.hp,1);
    replace(team,0,{...m,item:'heavydutyboots'});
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
    const [head,a,b]=targets(label,chosen,4).trim().split('\n');
    assert.equal(head,'4 3 2');
    assert.ok(a.endsWith(' 0 14 '+command));
    assert.ok(parseFloat(a)>0.6);
    assert.ok(Math.abs(parseFloat(a)+parseFloat(b)-1)<1e-9);
    assert.throws(()=>targets({...label,request:3},chosen,4),/misaligned/);
});

test('scaling needs evidence over both the smaller fit and parent',()=>{
    const report={'a/tactical':{score:0.5},'b/tactical':{score:0.56,gain:0.04},'b/random':{gain:0}};
    assert.ok(trend(report,'a','b').advance);
    report['b/tactical'].gain=0;
    assert.equal(trend(report,'a','b').advance,false);
    report['b/tactical'].gain=0.06;
    report['b/random'].gain=-0.06;
    assert.equal(trend(report,'a','b').advance,false);
});

test('combined search strength is independent from student strength',()=>{
    const report={'student/tactical':{approximate95:[-0.05,0.1]},'combined/teacher':{approximate95:[0.51,0.62]},
        'combined/random':{score:0.95},'teacher/random':{score:0.92},'combined/tactical':{score:0.68},'teacher/tactical':{score:0.64}};
    assert.deepEqual(verdict(report),{studentImproved:false,searchImproved:true});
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
