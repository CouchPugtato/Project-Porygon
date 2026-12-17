'use strict';

const test=require('node:test');
const assert=require('node:assert/strict');
const {Dex}=require('../external/pokemon-showdown/dist/sim');
const {Field,simulate,speed,hit,parse}=require('./defense');
const {response,forward}=require('./response_fit');
const {eligible}=require('./defense_match');

function field() {
    const board=new Field();
    for (const [id,name] of [['p1a','Pikachu'],['p1b','Arcanine'],['p2a','Gyarados'],['p2b','Golem']])
        board.event('|switch|'+id+': '+name+'|'+name+', L80|100/100');
    board.event('|turn|1');
    return board;
}

test('opponent labels preserve joint targeting and skip unobserved partners',()=>{
    const events=['|move|p2b: Golem|Earthquake|p1a: Pikachu','|move|p2a: Gyarados|Bounce|p1b: Arcanine'];
    assert.equal(response(events,'p1'),6);
    assert.equal(response(events.slice(0,1),'p1'),null);
    const {p}=forward({input:[[1]],output:Array.from({length:16},()=>[0])},[1]);
    assert.equal(p.reduce((a,b)=>a+b),1);
});

test('weather screens tailwind and terrain affect the appropriate attacks',()=>{
    const b=field(),a=b.sides.p1,t=b.sides.p2;
    const fire=Dex.moves.get('flamethrower');
    const amount=()=>hit(b,a.active[1],t.active[0],fire,t);
    const base=amount();
    b.event('|-weather|RainDance');
    assert.equal(amount(),base/2);
    b.event('|-sidestart|p2: Opponent|move: Light Screen');
    assert.ok(Math.abs(amount()-base/3)<1e-9);
    b.event('|-sideend|p2: Opponent|move: Light Screen');
    assert.equal(amount(),base/2);
    const before=speed(a.active[0],a);
    b.event('|-sidestart|p1: Us|move: Tailwind');
    assert.equal(speed(a.active[0],a),2*before);
    b.event('|-fieldstart|move: Psychic Terrain');
    assert.equal(hit(b,a.active[0],t.active[1],Dex.moves.get('quickattack'),t),0);
});

test('a shield blocks both attackers with lower reliability on consecutive turns',()=>{
    const board=field(),view=[board.sides.p1,board.sides.p2];
    const ctx={view,board,weights:[[0,0,0,0,0,0,0,0,0,0,0]],amount:()=>0.6};
    const attack={move:Dex.moves.get('tackle'),j:0};
    const world={draws:Array.from({length:4},()=>[0.7,0.5,0.5]),depth:1,response:[attack,attack]};
    const loss=action=>simulate(ctx,{actions:[action,null]},world).loss;
    assert.deepEqual(loss(null),[1,0]);
    assert.deepEqual(loss({shield:true}),[0,0]);
    board.event('|move|p1a: Pikachu|Protect|p1a: Pikachu');
    board.event('|turn|2');
    assert.deepEqual(loss({shield:true}),[1,0]);
    board.event('|-fail|p1a: Pikachu');
    assert.deepEqual(loss({shield:true}),[0,0]);
    assert.equal(view[0].active[0].hp,1);
});

test('replacement receives damage in the intended slot before attacks resolve',()=>{
    const board=field(),view=[board.sides.p1,board.sides.p2];
    const bench={...view[0].active[0],types:['Ground']};
    const request={active:[{}, {moves:[{id:'protect'}]}]};
    const actions=parse('/choose switch 3, move 1',request,[null,null,bench]);
    const attack={move:Dex.moves.get('thunderbolt'),j:0};
    const world={draws:Array.from({length:4},()=>[0.7,0.5,0.5]),depth:1,response:[attack,attack]};
    const ctx={view,board,weights:[[0,0,0,0,0,0,0,0,0,0,0]],
        amount:(u,t,m)=>Dex.getImmunity(m.type,t.types)?1:0};
    assert.deepEqual(simulate(ctx,{actions},world).loss,[0,0]);
    assert.deepEqual(simulate(ctx,{actions:[null,null]},world).loss,[1,0]);
});

test('distillation requires both tactical improvement and a direct win',()=>{
    const result={games:384,score:0.57,approximate95:[0.01,0.12]};
    const report={tactical:result,random:{games:384,gain:0,score:0.93}};
    const direct={games:384,approximate95:[0.51,0.64]};
    assert.ok(eligible(report,direct));
    assert.equal(eligible(report,{...direct,approximate95:[0.49,0.6]}),false);
    assert.equal(eligible({...report,tactical:{...result,approximate95:[0,0.15]}},direct),false);
});
