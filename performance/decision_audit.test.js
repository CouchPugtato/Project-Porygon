'use strict';

const test=require('node:test');
const assert=require('node:assert/strict');
const {order,summarize,protocol}=require('./decision_audit');
const {groups,calibration,locate,measure}=require('./reference_analysis');

test('world weights apply to every action with stable ties',()=>{
    const commands=['a','b','c'];
    const rows=[{weight:1,scores:[1,0,0]},{weight:3,scores:[0,1,1]}];
    assert.deepEqual(order(rows,commands),[
        {command:'b',value:0.75},{command:'c',value:0.75},{command:'a',value:0.25}]);
});

test('positive means alone cannot qualify unreliable comparisons',()=>{
    const good={stable:true,gap:0.1,gain:0.2,gains:[0.1,0.3]};
    const rows=Array(protocol.minimum).fill(good);
    assert.ok(summarize(rows).passed);
    assert.equal(summarize(rows.slice(1)).passed,false);
    assert.equal(summarize(rows.map(r=>({...r,gains:[-0.1,0.5]}))).passed,false);
    assert.equal(summarize(rows.concat(Array(50).fill({invalid:'weak evidence'}))).passed,false);
    assert.equal(summarize(rows.map(r=>({...r,gap:0.01}))).passed,false);
});

test('candidate attribution follows the furthest stage reached',()=>{
    const row={record:{simulated:['a']},shortlist:['a','b'],pool:[{command:'c'}]};
    assert.deepEqual(['a','b','c','d'].map(c=>locate(row,c)),['selection','search budget','shortlist','proposal']);
});

test('recommendations retain losses and account for positions without an override',()=>{
    const rows=[{kind:'x',selected:true,gain:0.25},{kind:'x',selected:true,gain:-0.125},
        {kind:'y',selected:false,gain:0.4},{kind:'y',selected:false,gain:0.3}];
    assert.equal(groups(rows,'kind').x.contribution.value,0.03125);
    assert.equal(calibration([{value:0.5,outcome:1,actual:0.5},{value:null,outcome:0}]).brier.value,0.25);
});

test('duplicate or unmatched reference draws invalidate the comparison',()=>{
    const position={commands:['a','b'],record:{detail:{played:'a'}}};
    const batch={actions:position.commands,rows:Array(8).fill({reply:'a',seed:1,scores:[0,1]}),effective:8};
    assert.throws(()=>measure(position,{choice:'b',first:batch,second:batch,tests:[batch,batch]}),/continuation/);
});
