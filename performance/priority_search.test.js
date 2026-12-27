'use strict';

const assert=require('node:assert/strict');
const test=require('node:test');
const {signals,priorityActions,allocate,unresolved}=require('./priority_search');
const {budgets}=require('./review_match');
const {schedule}=require('./decision_suite');

const view={request:{active:[{moves:[{id:'tackle'},{id:'tailwind'}]},{moves:[{id:'tackle'}]}]}};
const played='/choose move 1 1, move 1 1';
const speed='/choose move 2, move 1 1';
const swap='/choose switch 4, move 1 1';

test('priority counts pressure from both sides and the cost of commitments',()=>{
    const x=Array(30).fill(0);
    const record={agreement:true,tactical:played};
    const options={commands:[played],scores:[0.9,0.1]};
    assert.equal(signals(view,record,options,played,x).score,0);
    x[11]=1;
    x[21]=2;
    x[28]=1;
    options.commands.push(speed,swap);
    record.estimate={means:[0.54,0.53]};
    record.agreement=false;
    const s=signals(view,record,options,played,x);
    assert.equal(s.knockouts,2);
    assert.equal(s.score,7);
    assert.equal(s.uncertain,true);
});

test('each phase has its own allowance and low priority turns preserve the reserve',()=>{
    const high={score:5,uncertain:true};
    for (const {settings} of budgets) {
        const next=allocate(settings.budget);
        for (let i=0;i<settings.budget.opening;i++) assert.equal(next(i+1,false,high).phase,'opening');
        assert.equal(next(3,false,high),null);
        assert.equal(next(4,false,{score:1}),null);
        for (let i=0;i<settings.budget.middle;i++) {
            const result=next(5+i,false,high);
            assert.equal(result.depth,5);
            assert.equal(result.extra,settings.budget.extra);
        }
        assert.equal(next(9,false,high),null);
        assert.equal(next(10,true,high).depth,6);
        assert.equal(next(11,true,high),null);
    }
});

test('diversification preserves the original and only uses supplied commands',()=>{
    const options={commands:[played,played,played],proposal:{screened:[speed,swap]}};
    assert.deepEqual(priorityActions(view,options,played,3),[played,speed,swap]);
    assert.equal(priorityActions(view,options,played,2).length,2);
});

test('additional samples require noisy evidence near the decision boundary',()=>{
    const rows=values=>values.map(x=>({scores:[0.5,0.5+x]}));
    assert.ok(unresolved(rows([0.2,-0.1,0.1,0])));
    assert.ok(!unresolved(rows([0.3,0.4,0.3,0.4])));
    assert.ok(!unresolved(rows([0.05,0.05,0.05,0.05])));
});

test('budget trials share development draws but have distinct confirmation teams',()=>{
    const draws=stage=>budgets.map(b=>schedule(stage,'champion',b.attempt,b.base));
    const [a,b]=draws('screen');
    const [c,d]=draws('confirm');
    assert.deepEqual(a,b);
    assert.equal(new Set([a[0].seed,c[0].seed,d[0].seed]).size,3);
    assert.equal(schedule('field','run_0563').length,204);
});
