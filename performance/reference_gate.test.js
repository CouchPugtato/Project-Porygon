'use strict';

const test=require('node:test');
const assert=require('node:assert/strict');
const {stability,qualify,policyGains,agreedOnly}=require('./reference_gate');

test('agreement filter cannot select by continuation outcome',()=>{
    const row={selected:true,gain:0.1,gains:[0.1,0.1],stable:true,byPolicy:{defense:0.1,raw:0.2,attack:0.1}};
    const rows=Array(120).fill(row);
    assert.ok(agreedOnly(rows).passes);
    assert.equal(agreedOnly(rows.concat([{...row,stable:false,gain:1}])).gains.n,120);
    assert.equal(agreedOnly(rows.map(r=>({...r,gains:[-0.1,0.3]}))).passes,false);
    assert.equal(agreedOnly([]).passes,false);
});

test('policy gains normalize weights inside each opponent policy',()=>{
    const tests=[{rows:[{policy:'raw',weight:0.3,scores:[0,1]},
        {policy:'raw',weight:0.1,scores:[1,0]},{policy:'attack',weight:0.6,scores:[1,0]}]}];
    const result=policyGains(tests);
    assert.ok(Math.abs(result.raw-0.5)<1e-8);
    assert.equal(result.attack,-1);
});

test('independent recommendations must have evidence beyond the pilot',()=>{
    const row={selected:true,gain:0.1,repeated:true,stable:true,byPolicy:{defense:0.1,raw:0.2,attack:0.1}};
    const rows=Array(125).fill(row);
    const check=xs=>qualify({passed:true},stability(xs),0.8);
    assert.deepEqual(check(rows),[]);
    assert.ok(check(rows.slice(10)).includes('insufficient independent decisions'));
    assert.ok(check(rows.map(r=>({...r,stable:false}))).includes('unstable recommendations across depths'));
    assert.ok(check(rows.map(r=>({...r,byPolicy:{...r.byPolicy,attack:-0.3}}))).includes('response sensitivity'));
    assert.ok(qualify({passed:false},stability([]),0).length>0);
});
