'use strict';

const test=require('node:test');
const assert=require('node:assert/strict');
const {createFixture}=require('../tools/fixtures/position_simulator');
const {playerObservation}=require('../tools/position_simulator');
const {actionInput}=require('./preference_features');
const {blend}=require('./preference_search');
const {variants,train,compare,evaluate,select,generalizes}=require('./preference_model');

function rows() {
    return Array.from({length:120},(_,i)=>{
        const sign=i%2?1:-1;
        return {actions:[[0.1,-sign],[0.1,sign]],embedding:[0.4,-0.3],
            label:{confirmed:true,first:sign*(i<64?0.5:0.25),repeat:0.25*sign,audit:sign*0.125}};
    });
}

test('strong training precedes harder examples and excludes unconfirmed outcomes',()=>{
    const data=rows();
    data.push({...data[0],label:{...data[0].label,confirmed:false}});
    const high=train(data,'high'),mixed=train(data,'curriculum');
    assert.equal(high.size,64);
    assert.equal(mixed.easy,64);
    assert.equal(mixed.size,120);
    for (const r of data) r.label.audit=-r.label.audit;
    assert.deepEqual(train(data,'curriculum'),mixed);
});

test('the same scorer evaluates both orders of an action pair',()=>{
    const data=rows();
    for (const kind of variants) {
        const model=train(data,kind);
        const row=data[1];
        const a=compare(model,row),b=compare(model,{...row,actions:row.actions.slice().reverse()});
        assert.ok(a.override && !b.override);
        assert.equal(a.gap,-b.gap);
        assert.equal(a.spread,b.spread);
        assert.equal(compare(model,{...row,actions:[row.actions[0],row.actions[0]]}).gap,0);
    }
});

test('held out defaults and low quality changes block search integration',()=>{
    const data=rows();
    const {model}=select(variants.map(k=>train(data,k)),data);
    const result=evaluate(model,data);
    assert.ok(generalizes(result));
    assert.equal(result.overrides,60);
    assert.equal(result.tacticalRank.rate,0.5);
    assert.ok(!generalizes({...result,overrides:3}));
    assert.ok(!generalizes({...result,gainPerChange:{value:-0.01}}));
    assert.ok(!generalizes({...result,independentTactical:{rate:1}}));
});

test('the joint encoding distinguishes targets switches and tera using only visible information',()=>{
    const battle=createFixture();
    try {
        const view=playerObservation(battle,'p1'),before=structuredClone(view);
        const encode=cmd=>actionInput(view,'/choose '+cmd,Array(20).fill(0));
        const base=encode('move 1 1, move 1 2');
        assert.notDeepEqual(base,encode('move 1 2, move 1 2'));
        assert.notDeepEqual(base,encode('move 1 terastallize 1, move 1 2'));
        assert.deepEqual(encode('move 1 terastallize 1, move 1 2'),encode('move 1 1 terastallize, move 1 2'));
        assert.notDeepEqual(base,encode('switch 3, move 1 2'));
        assert.notDeepEqual(base,encode('move 1 1, move 2'));
        assert.deepEqual(view,before);
    } finally {battle.destroy();}
});


test('preference changes require adequate evidence and a close rollout',()=>{
    const tip={override:true,alternative:4,gap:0.18,spread:0.02};
    const decision={n:4,choice:0,means:[0.5,0.45,0.49]};
    const ids=[1,2,4];
    assert.equal(blend(decision,ids,tip),2);
    assert.equal(blend(decision,ids,null),0);
    assert.equal(blend(decision,ids,{...tip,override:false}),0);
    assert.equal(blend({...decision,n:2},ids,tip),0);
    assert.equal(blend({...decision,choice:1},ids,tip),1);
    assert.equal(blend({...decision,means:[0.6,0.41,0.5]},ids,tip),0);
    assert.equal(blend(decision,ids,{...tip,alternative:3}),0);
});
