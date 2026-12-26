'use strict';

const test=require('node:test');
const assert=require('node:assert/strict');
const {policy,trace,calibrate}=require('./advice_policy');
const {ranking,sample}=require('./advice_trial');
const {summarize}=require('./advice_replay');
const {train}=require('./preference_model');

const table={scale:10,limits:{support:0.62,attack:0.56}};
const tip={gap:0.05,spread:0.01,override:false,alternative:2,kind:'attack'};

test('current decisions stay fixed while calibration uses the category and model scale',()=>{
    const p=policy('current',table);
    assert.equal(p.assess(tip).override,false);
    assert.equal(p.choose({},[],tip,2),2);
    const alt=policy('calibrated',table);
    assert.ok(alt.assess(tip).override);
    assert.ok(!alt.assess({...tip,kind:'support'}).override);
    assert.ok(!policy('calibrated',{...table,scale:2}).assess(tip).override);
});

test('calibration ignores independent simulation outcomes',()=>{
    const rows=Array.from({length:60},(_,i)=>{
        const y=i%2?1:-1;
        return {actions:[[0],[y]],kind:'attack',label:{confirmed:true,first:y/2,repeat:y/4,audit:y}};
    });
    const m=train(rows,'curriculum');
    const before=calibrate(m,rows);
    for (const r of rows) r.label.audit*=-1;
    assert.deepEqual(calibrate(m,rows),before);
});

test('extra worlds require an uncertain and consequential contest',()=>{
    const p=policy('combined',table);
    const proposal=p.assess({...tip,gap:0.12});
    const rows=[0.1,-0.1,0.1,-0.1].map(x=>({scores:[0.5,0.5+x]}));
    assert.ok(p.extend(proposal,rows,[1,2]));
    assert.ok(!p.extend(proposal,rows,[1,3]));
    assert.ok(!p.extend(proposal,Array(4).fill(rows[0]),[1,2]));
    assert.equal(p.choose({means:[0.6,0.4],choice:0,n:4},[1,2],proposal,0),0);
    assert.equal(p.choose({means:[0.6,0.59],choice:0,n:4},[1,2],proposal,0),1);
});

test('rejected proposals are paired with the actual decision and accepted proposals with the reference',()=>{
    const r={preference:tip,reason:'rollout',proposed:'b',tactical:'a',detail:{played:'c',accepted:false}};
    assert.equal(trace(r).reason,'threshold');
    assert.deepEqual(sample([{}],[r],1).problem.commands,['c','b']);
    r.detail={played:'b',accepted:true};
    assert.deepEqual(sample([{}],[r],0).problem.commands,['a','b']);
    r.detail={played:'a',accepted:false};
    r.reason='weak evidence';
    assert.equal(sample([{}],[r],0).problem,null);
});

test('replay gate requires net benefit and sufficient successful probes',()=>{
    const make=gain=>({choice:{accepted:true,phase:'middle',kind:'attack',reason:'accepted'},gain});
    assert.ok(!summarize(Array(31).fill(make(0.25))).passed);
    assert.ok(!summarize(Array(100).fill(make(-0.25))).passed);
    const ok=summarize(Array(100).fill(make(0.25)));
    assert.ok(ok.passed);
    assert.equal(ok.groups.accepted.n,100);
});

test('the winner must beat the same size control',()=>{
    const reports=[250,500,1000].flatMap(size=>['current','calibrated','adaptive','learned','combined'].map(mode=>
        ({stage:'screen',size,mode,reliable:true,score:{games:180,score:mode==='current'?0.54:0.52}})));
    assert.deepEqual(ranking(reports),[]);
    reports[4].score.score=0.55;
    assert.equal(ranking(reports)[0].mode,'combined');
});

