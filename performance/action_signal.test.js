'use strict';

const test=require('node:test');
const assert=require('node:assert/strict');
const {plan,delta,reliability,summarize}=require('./action_signal');

function sample(left,right,i) {
    const panels=[left,right].map((margin,p)=>Array.from({length:plan.worlds},(_,j)=>({
        seed:i*100+p*plan.worlds+j,reply:'move 1 1, move 1 2',weight:1/plan.worlds,
        scores:j>=Math.abs(margin)?[1,1]:margin>0?[0,1]:[1,0]
    })));
    return {panels,key:'battle'+i,team:'team'+i,turn:3};
}

test('a margin compares paired terminal outcomes with ties preserved',()=>{
    const {panels}=sample(2,-1,0);
    assert.equal(delta(panels[0]),0.25);
    assert.equal(delta(panels[1]),-0.125);
    panels[1][0].weight=0.25;
    assert.equal(delta(panels[1],true),-2/9);
    assert.throws(()=>delta(panels[1].slice(1)),/incomplete/);
    panels[0][3].scores[1]=NaN;
    assert.throws(()=>delta(panels[0]),/invalid/);
});

test('both groups must independently express a preference',()=>{
    const result=reliability([sample(0,1,0),sample(0,0,1),sample(2,-2,2)]);
    assert.equal(result.signs.n,1);
    assert.equal(result.oneTied,1);
    assert.equal(result.bothTied,1);
    assert.equal(result.passed,false);
    assert.equal(reliability([sample(0,0,1)]).passed,false);
});

test('a constant winner cannot establish position dependent preferences',()=>{
    const rows=Array.from({length:plan.positions},(_,i)=>sample(-1,-1,i));
    const report=reliability(rows);
    assert.equal(report.signs.rate,1);
    assert.equal(report.independentAgreement,1);
    assert.equal(report.passed,false);
});

test('balanced repeatable preferences clear the gate while reused observations fail',()=>{
    const rows=Array.from({length:plan.positions},(_,i)=>sample(i%2?1:-1,i%2?1:-1,i));
    const result=summarize([{rows,next:rows.length,rejected:{}}]);
    assert.equal(result.passed,true);
    assert.equal(result.primary.ceiling,1);
    rows[1].team=rows[0].team;
    assert.throws(()=>summarize([{rows}]),/duplicate/);
    rows[0].panels[1][0].seed=rows[0].panels[0][0].seed;
    assert.throws(()=>reliability(rows),/reused/);
});

test('the threshold applies to agreement and the number of independent decisions',()=>{
    const rows=Array.from({length:100},(_,i)=>sample(i%2?1:-1,(i%2?1:-1)*(i<64?1:-1),i));
    assert.equal(reliability(rows).passed,false);
    assert.equal(reliability(rows.slice(0,64)).passed,false);
    rows[64]=sample(-1,-1,64);
    assert.equal(reliability(rows).passed,true);
});

