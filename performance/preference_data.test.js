'use strict';

const test=require('node:test');
const assert=require('node:assert/strict');
const {assess,summarize,plan}=require('./preference_data');

function example(i,...gaps) {
    const groups=gaps.map((gap,j)=>Array.from({length:8},(_,k)=>({
        seed:i*32+j*8+k,weight:0.125,reply:'move 1 1, move 1 2',
        scores:k>=Math.abs(gap)?[0,0]:gap>0?[0,1]:[1,0]
    })));
    return {groups,team:'team'+i,key:'position'+i};
}

function report(rows) {
    return summarize([{rows,next:rows.length}]);
}

test('the verification outcome has no effect on label selection',()=>{
    const yes=assess(example(0,3,1,1,8).groups);
    const no=assess(example(0,3,1,1,-8).groups);
    assert.ok(yes.confirmed && no.confirmed);
    assert.equal(yes.first,plan.margin);
    assert.equal(yes.repeat,0.125);
    assert.equal(no.repeat,yes.repeat);
    assert.equal(no.audit,-1);
    assert.equal(assess(example(0,3,1,0).groups).confirmed,false);
});

test('reused seeds and partial confirmations are rejected',()=>{
    const {groups}=example(1,4,4,3,4);
    groups[3][0].seed=groups[0][0].seed;
    assert.throws(()=>assess(groups),/overlapping/);
    assert.throws(()=>assess(groups.slice(0,2)),/incomplete/);
    assert.throws(()=>assess(groups.slice(0,3)),/missing/);
    assert.throws(()=>report([example(1,3)]),/unverified/);
});

test('screening failures and tied repeats stay in the denominator',()=>{
    const result=report([example(1,-3,-1,-2,-5),example(2,3,1,-1),example(3,2),example(4,-4,1,2)]);
    assert.equal(result.screened,4);
    assert.equal(result.selected,3);
    assert.equal(result.ties,1);
    assert.equal(result.agreement.n,2);
    assert.equal(result.confirmed,1);
    assert.equal(result.passed,false);
});

test('a default preference alone cannot pass without useful switches',()=>{
    const rows=Array.from({length:100},(_,i)=>example(i,-3,-2,-1,-2));
    assert.equal(report(rows).passed,false);
    for (let i=0;i<40;i++) rows[i]=example(i,3,2,1,-1);
    assert.equal(report(rows).passed,false);
    for (let i=0;i<40;i++) rows[i]=example(i,3,2,1,1);
    assert.equal(report(rows).passed,true);
    rows[1].team=rows[2].team;
    assert.throws(()=>report(rows),/duplicate/);
});

