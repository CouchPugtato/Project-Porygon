'use strict';

const test=require('node:test');
const assert=require('node:assert/strict');
const {selection,accept,reviewer}=require('./depth_review');

test('review preserves the actual played command and broadens the shortlist',()=>{
    const o={commands:['a','b','c','d','e'],proposal:{screened:['b','f','g','h']}};
    assert.deepEqual(selection(o,{simulated:['b','a']},'c',7),['c','b','a','d','e','f','g']);
});

test('review needs the same alternative twice and a meaningful final margin',()=>{
    const first=[{command:'b',value:0.7},{command:'a',value:0.3}];
    assert.equal(accept(first,first,'a'),'b');
    assert.equal(accept(first,[{command:'c',value:1},...first],'a'),'a');
    assert.equal(accept(first,[first[0],{command:'a',value:0.69}],'a'),'a');
    assert.equal(accept(first,first,'b'),'b');
});

test('replacement turns and spent budgets retain the original action',async()=>{
    const review=reviewer(null,{limit:3});
    for (const phase of ['move','switch']) {
        assert.equal(await review([],{phase},null,null,0,{worlds:8,update:{effective:6}},2),2);
    }
});
