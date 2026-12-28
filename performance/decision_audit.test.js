'use strict';

const test=require('node:test');
const assert=require('node:assert/strict');
const {order,summarize,protocol}=require('./decision_audit');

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
    assert.equal(summarize(rows.map(row=>({...row,gains:[-0.1,0.5]}))).passed,false);
    assert.equal(summarize(rows.concat(Array(50).fill({invalid:'weak evidence'}))).passed,false);
    assert.equal(summarize(rows.map(row=>({...row,gap:0.01}))).passed,false);
});
