'use strict';

const test=require('node:test');
const assert=require('node:assert/strict');
const {stage,generate,hypotheses,replay,stakes}=require('./stage_world');
const {gap,stop,select,plan,phases}=require('./stage_pilot');
const {inspect,summarize,evaluate}=require('./stage_report');
const {Rollouts,choiceReason}=require('./rollout_pair');
const {prior}=require('./rollout_world');
const {examples,assess,diagnostic}=require('./stage_value');

function fixture(index) {
    const panels=[8,16].map((n,p)=>Array.from({length:n},(_,j)=>({
        scores:[0,1],branches:j?2:3,roster:String(p*20+j),seed:p*20+j
    })));
    return {index,phase:phases[index],complete:true,skips:{},sample:{seed:index,key:'sample'+index,
        panels,commands:['a','b'],attempts:[8,16],rejected:{},retries:{},flags:['knockout']}};
}

test('public turns and losses separate opening middle and late decisions',()=>{
    const log=Array(6).fill('|faint|p1a: Unit 1');
    assert.equal(stage({turn:1,log:[]}), 'opening');
    assert.equal(stage({turn:2,log:log.slice(0,3)}),null);
    assert.equal(stage({turn:4,log:log.slice(0,5)}),'midgame');
    assert.equal(stage({turn:7,log}),'endgame');
    const x=Array(40).fill(0);
    x[35]=0.6;
    const flags=stakes([{x,actions:[{switch:{}},{move:{id:'tailwind'}}]}]);
    assert.deepEqual(flags,['knockout','defense','speed']);
    const choice=select([{phase:'opening',flags},{phase:'midgame',flags:['defense']},
        {phase:'midgame',flags}], 'midgame');
    assert.equal(choice.flags.length,3);
});

test('search stops for dominance in either direction and the evaluation budget stays fixed',()=>{
    const win={scores:[0,1]},loss={scores:[1,0]},tie={scores:[0.5,0.5]};
    assert.equal(gap(loss),-1);
    for (const row of [win,loss]) {
        assert.equal(stop(Array(8).fill(row),0),true);
        assert.equal(stop(Array(8).fill(row),1),false);
        assert.equal(stop(Array(16).fill(row),1),true);
    }
    assert.equal(stop(Array(16).fill(tie),0),true);
    const close=Array.from({length:48},(_,i)=>i%2?win:loss);
    assert.equal(stop(close.slice(0,32),0),false);
    assert.equal(stop(close,0),true);
    assert.equal(close.length+plan.holdout,64);
});

test('repeated chance seeds and sampling past a stopping point fail validation',()=>{
    const state=fixture(0);
    assert.equal(inspect(state).fresh,16);
    state.sample.panels[1][0].seed=0;
    assert.throws(()=>inspect(state),/sampling mismatch/);
    state.sample.panels[0].push(...state.sample.panels[0].map(r=>({...r,branches:2})));
    assert.throws(()=>inspect(state),/sampling budget/);
});

test('correctly choosing a constant teacher cannot clear the gain requirement',()=>{
    const states=phases.map((_,i)=>fixture(i));
    const report=summarize(states);
    assert.equal(report.overall.signs.rate,1);
    assert.equal(report.overall.checks.teacher,false);
    assert.equal(report.trainingEligible,false);
    assert.equal(diagnostic(states).status,'blocked by search reliability');
    states[0].sample.key=states[1].sample.key;
    assert.throws(()=>summarize(states),/duplicated/);
});

test('held out gains compare the search decision with both alternatives',()=>{
    const results=Array.from({length:100},(_,i)=>{
        const row=inspect(fixture(0));
        const sign=i%2?1:-1;
        return {...row,panels:[sign,sign*0.25]};
    });
    const report=evaluate(results);
    assert.equal(report.heldOutGain.value,0.125);
    assert.equal(report.versusTeacher.value,0.125);
    assert.equal(report.eligible,true);
    for (const r of results) r.panels=[0,0];
    assert.equal(evaluate(results).eligible,false);
});

test('choice errors retain their cause',()=>{
    assert.equal(choiceReason('is trapped'),'trapped');
    assert.equal(choiceReason('needs a target'),'target');
    assert.equal(choiceReason('move is disabled'),'disabled');
});

test('reconstruction matches visible history and rejects altered damage or requests',
    {skip:process.env.PORYGON_ROLLOUT_INTEGRATION!=='1'},async()=>{
        const pool=await prior();
        const model=(await require('./search_data').models())[0];
        const data=await require('./forecast_player').settings();
        const runner=new Rollouts(model,data);
        try {
            const {teams,candidates}=await generate(pool,runner,522001,'p2');
            for (const phase of ['midgame','endgame']) {
                const row=select(candidates,phase);
                assert.ok(row);
                const position=replay(row,teams);
                assert.ok(position);
                const bad=structuredClone(row);
                const i=bad.view.log.findIndex(line=>line.startsWith('|-damage|'));
                assert.ok(i>=0);
                bad.view.log[i]+=' altered';
                assert.equal(replay(bad,teams),null);
                const changed=structuredClone(row);
                changed.view.request.active[0].moves[0].pp++;
                assert.equal(replay(changed,teams),null);
                const first=hypotheses(row,teams,pool,45);
                assert.deepEqual(first,hypotheses(row,teams,pool,45));
                assert.deepEqual(first.p2,teams.p2);
                const one=await runner.matched({position},row,89,false,true);
                assert.deepEqual(one,await runner.matched({position},row,89,true,true));
            }
        } finally {await runner.close();}
    });

test('action value examples exclude comparison outcomes and retain action symmetry',()=>{
    const {sample}=fixture(0);
    sample.x=[[1,2],[3,4]];
    const labels=examples(sample);
    for (const row of sample.panels[1]) row.scores.reverse();
    assert.deepEqual(examples(sample),labels);
    sample.x.reverse();
    for (const row of sample.panels[0]) row.scores.reverse();
    assert.deepEqual(examples(sample),labels.reverse());
    const tied=assess([{delta:0.9,target:0}]);
    assert.equal(tied.ranking,null);
    assert.equal(tied.passed,false);
});
