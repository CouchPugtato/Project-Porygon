'use strict';

const test=require('node:test');
const assert=require('node:assert/strict');
const {assignment,select,promote,plan}=require('./curve_live');

test('all training seeds play equal numbers of complete mirrored groups',()=>{
    const teamSeeds=new Set();
    for (const stage of ['screen','confirm',...plan.opponents]) {
        const count=plan[stage]??plan.field;
        const group=['random','tactical'].includes(stage)?2:4;
        for (let lane=0;lane<3;lane++) {
            const counts=Array(5).fill(0);
            const seed=assignment(stage,lane,0).seed;
            assert.ok(!teamSeeds.has(seed));
            teamSeeds.add(seed);
            for (let n=0;n<count;n+=group) {
                const draws=Array.from({length:group},(_,i)=>assignment(stage,lane,n+i));
                assert.equal(new Set(draws.map(d=>d.model)).size,1);
                assert.equal(new Set(draws.map(d=>Math.floor(d.index/2))).size,1);
                assert.equal(new Set(draws.map(d=>d.index%2+2*d.reverse)).size,group);
                counts[draws[0].model]+=group;
            }
            assert.deepEqual(counts,Array(5).fill(count/5));
        }
    }
});

test('incomplete or unreliable comparisons cannot determine a finalist',()=>{
    const reports=plan.sizes.map((size,i)=>({stage:'screen',id:'test',size,reliable:i<2,
        score:{games:240,score:[0.51,0.52,0.59][i]}}));
    assert.equal(select(reports),500);
    reports[0].score.score=0.52;
    assert.equal(select(reports),250);
    reports.forEach(r=>r.score.score=0.5);
    assert.equal(select(reports),null);
    reports[1].score.games--;
    assert.throws(()=>select(reports));
});

test('confirmation requires a reliable independent lead and paired evidence',()=>{
    const report={stage:'confirm',reliable:true,score:{games:600,score:0.55,paired:{twoSided:0.049}}};
    assert.ok(promote(report));
    assert.equal(promote({...report,stage:'screen'}),false);
    assert.equal(promote({...report,reliable:false}),false);
    report.score.paired.twoSided=0.05;
    assert.equal(promote(report),false);
    report.score.paired.twoSided=0.01;
    report.score.score=0.54;
    assert.equal(promote(report),false);
});
