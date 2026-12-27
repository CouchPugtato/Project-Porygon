'use strict';

const test=require('node:test');
const assert=require('node:assert/strict');
const {label,fit,split,firstIndex}=require('./search_student');

function panel(i,b=1) {
    return {actions:['a','b'],effective:8,rank:[{command:'b',value:b},{command:'a',value:0}],
        rows:Array.from({length:8},(_,j)=>({seed:i*8+j,world:'team'+j,scores:[0,b]}))};
}

test('teacher requires separate panels and agreement through terminal play',()=>{
    const a=panel(0),b=panel(1),c=panel(2),d=panel(3);
    assert.deepEqual(label(a,b,[c,d]),{first:1,repeat:1,confirmed:true});
    assert.equal(label(a,b,[c,c]),null);
    assert.equal(label(a,b,[c,panel(3,0)]),null);
    assert.equal(label(a,b,[c,panel(3,0.8)]),null);
    assert.equal(label(a,panel(1,0.01),[c,d]),null);
    a.rank.reverse();
    assert.equal(label(a,b,[c,d]),null);
});

test('student rejects diagnostics and repeated teams before fitting',()=>{
    const i=firstIndex;
    const row={source:'independent_search_teacher',i,seed:573000000+i*10,split:split(i)};
    assert.equal(fit([row]).passed,false);
    assert.throws(()=>fit([row,row]));
    assert.throws(()=>fit([{...row,source:'diagnostic'}]));
    assert.throws(()=>fit([{...row,split:'train'}]));
    assert.throws(()=>fit([{...row,i:1}]));
});

test('all sides and opponents occur in every split',()=>{
    const counts={};
    for (let i=firstIndex;i<firstIndex+60;i++) (counts[split(i)]??=new Set()).add(i%12);
    for (const name of ['train','validation','holdout']) assert.equal(counts[name].size,12);
});
