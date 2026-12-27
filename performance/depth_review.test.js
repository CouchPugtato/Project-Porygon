'use strict';

const test=require('node:test');
const assert=require('node:assert/strict');
const {selection,accept,reviewer,finalistsFor}=require('./depth_review');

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

test('fast review confirms just the leading challenger against the original',()=>{
    const first=[{command:'b',value:0.7},{command:'c',value:0.65},{command:'a',value:0.3}];
    assert.deepEqual(finalistsFor(first,'a',{finalists:1}),['a','b']);
    assert.deepEqual(finalistsFor(first,'a',{}),['a','b','c']);
    assert.deepEqual(finalistsFor(first,'b',{}),[]);
    assert.deepEqual(finalistsFor(first,'c',{margin:0.1}),[]);
    assert.deepEqual(finalistsFor(first,'missing',{}),[]);
});

test('reuse requires the exact decision and never confirms on the screening sample',async()=>{
    const view={phase:'move'};
    const worlds=Array.from({length:4},()=>({weight:0.25}));
    const config={seed:1,check:async()=>{},reviewWorlds:{view,worlds},rebuildMs:100};
    const record={worlds:4,index:0,update:{effective:4}};
    const review=reviewer(null,{limit:1,width:2,reuse:true,samples:4});
    const runner={matched:async()=>({scores:[1,0]})};
    assert.equal(await review([runner],view,{commands:['a','b']},config,Infinity,record,0),0);
    assert.equal(record.review.reused,true);
    assert.equal(record.review.branches,8);
    assert.equal(record.review.reason,'incumbent preferred');
});
