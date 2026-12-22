'use strict';

const assert=require('node:assert/strict');
const test=require('node:test');
const {inferenceSeed}=require('../tools/counterfactual_rollout');
const {protocol,lanes,drawTable,decision,fitOne,predictions}=require('./learning_curve');
const {train}=require('./preference_model');

test('the learning curve reserves disjoint teams and complete panels before play',()=>{
    const prior=inferenceSeed(inferenceSeed(lanes('fresh')[0].seed+7000000,0,7),0,7);
    const draws=drawTable([prior]);
    const used=new Set([prior]);
    const teams=new Set();
    for (const [split,target] of Object.entries(protocol.targets)) {
        const jobs=lanes(split);
        assert.equal(jobs.reduce((n,r)=>n+r.goal,0),target);
        for (const [i,job] of jobs.entries()) {
            assert.ok(!teams.has(job.seed));
            teams.add(job.seed);
            assert.equal(draws[split][i].length,4500);
            for (const seed of draws[split][i]) for (let j=0;j<32;j++)
                used.add(inferenceSeed(seed,j,7));
        }
    }
    assert.equal(used.size,1+4*3*4500*32);
});

test('each seed changes the initial weights without admitting audit labels',()=>{
    const rows=Array.from({length:32},(_,i)=>{
        const y=i%2?1:-1;
        return {actions:[[0,-y],[0,y]],label:{first:y/2,repeat:y/4,audit:y,confirmed:true}};
    });
    const models=protocol.seeds.map(seed=>fitOne(rows,seed));
    assert.equal(new Set(models.flatMap(m=>m.members.map(net=>net.hidden[0][0]))).size,25);
    assert.deepEqual(train(rows,'curriculum'),fitOne(rows,54901));
    const changed=rows.map(r=>({...r,label:{...r.label,audit:-r.label.audit}}));
    assert.deepEqual(models[0],fitOne(changed,protocol.seeds[0]));
    const {runs,avg}=predictions(models,rows);
    assert.equal(runs.length,5);
    assert.ok(avg.every((v,i)=>v*rows[i].label.repeat>0));
});

test('two successful seeds or a calibration regression block expansion',()=>{
    const row=x=>({rank:x,independent:x,gain:x,brier:1-x});
    const small={values:Array(200).fill(row(0.5)),seeds:Array(5).fill(row(0.5))};
    const large={values:Array(200).fill(row(0.6)),seeds:[0.6,0.6,0.5,0.5,0.5].map(row)};
    assert.equal(decision(small,large).passed,false);
    large.seeds[2]=row(0.6);
    assert.equal(decision(small,large).passed,true);
    large.values=large.values.map(v=>({...v,brier:0.51}));
    assert.equal(decision(small,large).passed,false);
});

