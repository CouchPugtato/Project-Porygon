'use strict';

const test=require('node:test');
const assert=require('node:assert/strict');
const {schedule,opponents,evaluate}=require('./decision_suite');

test('a fresh experiment rejects results from the prior seed range',()=>{
    const rows=schedule('screen','champion').map(r=>({...r,score:1,confirmed:0}));
    assert.throws(()=>evaluate(rows,'screen','champion',0,620000000));
    assert.throws(()=>schedule('screen','champion',0,-1));
});

test('development teams match and confirmation seeds remain independent',()=>{
    assert.deepEqual(schedule('screen','champion'),schedule('screen','champion',2));
    const seeds=new Set();
    for (const stage of ['screen','confirm','field']) {
        for (const i of stage==='screen'?[0]:[0,1,2]) {
            const games=schedule(stage,'champion',i);
            for (const seed of new Set(games.map(g=>g.seed))) {
                assert.ok(!seeds.has(seed));
                seeds.add(seed);
            }
        }
    }
});

test('every field opponent has paired teams and balanced sides',()=>{
    for (const name of opponents) {
        const rows=schedule('field',name).map(r=>({...r,score:0.5,confirmed:0}));
        const result=evaluate(rows,'field',name);
        assert.equal(result.score??result.value,0.5);
        assert.equal(result.games,204);
        assert.throws(()=>evaluate(rows.slice(1),'field',name));
    }
});

test('only independent confirmation can clear direct evidence',()=>{
    for (const stage of ['screen','confirm']) {
        const rows=schedule(stage,'champion').map(r=>({...r,score:1,confirmed:0}));
        assert.equal(evaluate(rows,stage,'champion').clearedDirect,stage==='confirm');
        rows[1]=rows[0];
        assert.throws(()=>evaluate(rows,stage,'champion'));
    }
});
