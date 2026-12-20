'use strict';

const test=require('node:test');
const assert=require('node:assert/strict');
const {playerObservation}=require('../tools/position_simulator');
const {createFixture}=require('../tools/fixtures/position_simulator');
const {StrategyBoard,fromView,threats}=require('./strategy_features');
const {fit,metrics,initialize,value}=require('./strategy_value');
const {Leaf,needsMore,responses}=require('./strategy_leaf');
const {pairedEvidence}=require('./live_trial');
const {seedFor,blocks,split}=require('./strategy_data');

test('unrevealed items moves and reserves do not change evaluation inputs',()=>{
    const first=createFixture(),second=createFixture({changeTeams:teams=>{
        teams[1][0].item='Leftovers';
        teams[1][0].moves=['rest','body slam','protect','crunch'];
        teams[1][2].species='Alakazam';
        teams[1][2].ability='Synchronize';
    }});
    try {
        const view=playerObservation(first,'p1');
        const before=structuredClone(view);
        const x=fromView(view);
        assert.deepEqual(x,fromView(playerObservation(second,'p1')));
        assert.deepEqual(before,view);
        assert.equal(x.length,65);
        assert.ok(x.every(Number.isFinite));
    } finally {first.destroy();second.destroy();}
});

test('weather upkeep does not reset the clock and public expiration clears it',()=>{
    const b=new StrategyBoard();
    for (const line of ['|turn|2','|-weather|RainDance','|-sidestart|p1: A|move: Tailwind',
        '|-fieldstart|move: Grassy Terrain','|turn|4','|-weather|RainDance|[upkeep]']) b.event(line);
    assert.equal(b.remaining('raindance'),0.6);
    assert.equal(b.remaining('tailwind','p1'),0.5);
    assert.equal(b.remaining('grassyterrain'),0.6);
    b.event('|-swapsideconditions');
    assert.equal(b.remaining('tailwind','p2'),0.5);
    b.event('|-weather|none');
    assert.equal(b.remaining('raindance'),0);
});

test('room reverses speed order while priority remains available',()=>{
    const board=new StrategyBoard();
    const a={types:['Normal'],hp:1,stats:{spe:151,atk:200,def:100,hp:300},level:100,moves:['tackle'],boosts:{}};
    const b={...a,stats:{...a.stats,spe:99}};
    const calculate=()=>threats(board,[a],[b],{},{},false)[0][0];
    assert.ok(calculate().first>0);
    board.event('|-fieldstart|move: Trick Room');
    assert.equal(calculate().first,0);
    a.moves.push('quickattack');
    assert.ok(calculate().priority>0);
    board.event('|-fieldstart|move: Psychic Terrain');
    assert.equal(calculate().priority,0);
});

test('cached public values ignore future events and recompute after visible changes',async()=>{
    const battle=createFixture();
    try {
        const view=playerObservation(battle,'p1');
        const leaf=new Leaf(null,initialize([{x:fromView(view)}],'strategic'));
        const a=await leaf.evaluate(view),b=await leaf.evaluate(view);
        assert.equal(a.score,b.score);
        assert.equal(b.cached,true);
        const next={...view,log:[...view.log,'|-fieldstart|move: Trick Room']};
        assert.equal((await leaf.evaluate(next)).cached,false);
    } finally {battle.destroy();}
});

test('only close noisy comparisons receive extra samples',()=>{
    const panel=gaps=>gaps.map(gap=>({scores:[0.5,0.5+gap]}));
    assert.ok(needsMore(panel([-0.1,0.2,0.1,-0.1])));
    assert.ok(!needsMore(panel([-0.1,-0.1,-0.1,-0.1])));
    assert.ok(!needsMore(panel([0.2,0.21,0.19,0.22])));
    assert.deepEqual([0,1,2,3].map(responses),['defense','attack','defense','raw']);
});

test('team draws stay disjoint across training selection and test',()=>{
    const seen=new Set();
    for (let b=0;b<blocks;b++) for (let i=0;i<3;i++) {
        const seed=seedFor(i,b);
        assert.ok(!seen.has(seed));
        seen.add(seed);
    }
    assert.deepEqual([19,20,23,24].map(split),['fit','selection','selection','test']);
});

test('paired outcomes update the scorer in the correct direction',async()=>{
    const a={x:[1,1],y:1},b={x:[-1,1],y:0};
    const data={rows:Array.from({length:80},()=>[a,b]),pairs:[[a,b],[b,a]]};
    const {net}=await fit('paired',data,data,async()=>{});
    assert.ok(value(net,a)>value(net,b));
    const result=metrics(net,data);
    assert.equal(result.rank,1);
    assert.ok(result.brier<0.05);
    assert.throws(()=>value(net,{x:[1]}),/width/);
});

test('paired evidence counts mirrored seats only once',()=>{
    const rows=[1,1,0.5,0.5,0,0,0,0].map((score,i)=>({lane:0,index:Math.floor(i/2),score}));
    assert.deepEqual(pairedEvidence(rows),{wins:1,ties:0,losses:1,twoSided:1});
});

