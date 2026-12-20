'use strict';

const test=require('node:test');
const assert=require('node:assert/strict');
const {canonical,source,rankDamage}=require('./expanded_actions');
const {plan,race,next,collect}=require('./expanded_pilot');
const {inspect,verify,summarize}=require('./expanded_report');
const {prior}=require('./rollout_world');
const {examples,diagnostic,concordance}=require('./expanded_value');
const {Rollouts}=require('./rollout_pair');
const {models}=require('./search_data');
const {verified}=require('./native');
const {settings}=require('./forecast_player');
const {replay}=require('./stage_world');
const {checkWorldChoice}=require('../tools/opening_actions');

function fixture(index=0) {
    const commands=['move 1 1','move 1 2','switch 3','move 2 1','move 2 2'].map(c=>'/choose '+c+', move 3');
    const sample={commands,panels:[[],[]],key:String(index),seed:index,x:commands.map(()=>Array(20).fill(1)),
        rejected:{},retries:{},attempts:[0,0],legal:300,screened:16,kinds:commands.map(()=>'attack')};
    for (const [p,panel] of sample.panels.entries()) {
        while (next(sample,p).length) {
            const ids=next(sample,p);
            const scores=commands.map((_,i)=>ids.includes(i)?Number(i===3):null);
            panel.push({scores,branches:ids.length+Number(!panel.length),roster:String(panel.length),seed:p*100+panel.length});
            sample.attempts[p]++;
        }
    }
    return {index,phase:plan.phases[index],sample,skips:{},complete:true};
}

test('tera spellings preserve both slots and targets',()=>{
    assert.equal(canonical('/choose move 1 terastallize -2, move 2 1'),'move 1 -2 terastallize, move 2 1');
    assert.equal(canonical('/choose switch 4, move 3 terastallize 2'),'switch 4, move 3 2 terastallize');
    assert.equal(canonical('/choose move 1 1, move 3 terastallize'),'move 1 1, move 3 terastallize');
    const targets=[{hp:1},{hp:1}];
    assert.ok(rankDamage([1.05,0],targets)>rankDamage([0.55,0.5],targets));
});

test('the adaptive baseline stops independently and never sees the new candidates',()=>{
    const state=fixture();
    const [panel]=state.sample.panels;
    assert.equal(panel.length,32);
    assert.equal(race(panel,5).count,16);
    assert.equal(panel[8].scores.filter(x=>x!==null).length,4);
    assert.equal(panel[16].scores.filter(x=>x!==null).length,3);
    const result=inspect(state);
    assert.equal(result.winner,3);
    assert.equal(result.baseline,0);
    assert.equal(result.gain,1);
    for (const r of state.sample.panels[1]) r.scores=[1,0,0,0,0];
    const reversed=inspect(state);
    assert.equal(reversed.winner,result.winner);
    assert.equal(reversed.gain,-1);
});

test('a noisy baseline can request additional paired simulations after the expanded race',()=>{
    const rows=Array.from({length:48},(_,i)=>({scores:[i%2,1-i%2,0,1,0]}));
    assert.deepEqual(race(rows.slice(0,32),5).next,[0,1]);
    const result=race(rows,5);
    assert.equal(result.count,48);
    assert.equal(result.baseline,0);
    assert.equal(result.expanded[0],3);
});

test('integrity checks reject missing scores repeated seeds and duplicate actions',()=>{
    const state=fixture();
    const rows=state.sample.panels[0];
    rows[0].scores[2]=null;
    assert.throws(()=>verify(state),/coverage/);
    rows[0].scores[2]=0;
    rows[0].seed=rows[1].seed;
    assert.throws(()=>verify(state),/coverage/);
    state.sample.commands[3]=state.sample.commands[1];
    assert.throws(()=>verify(state),/invalid sample/);
});

test('all parent ties keep the parent and block learning',()=>{
    const states=plan.phases.map((_,i)=>fixture(i));
    for (const {sample} of states) for (const r of sample.panels.flat()) {
        r.scores=r.scores.map(s=>s===null?null:0);
    }
    // elimination order changes with ties
    for (const {sample} of states) for (let i=16;i<32;i++)
        sample.panels[0][i].scores=[0,0,0,null,null];
    const report=summarize(states);
    assert.equal(report.trainingEligible,false);
    assert.equal(report.overall.selectedNew,0);
    assert.equal(report.overall.signs,null);
    assert.equal(diagnostic(states).status,'blocked by search reliability');
});

test('live choices pass native validation and restore the same result after interruption',
    {skip:process.env.PORYGON_ROLLOUT_INTEGRATION!=='1'},async()=>{
        const pool=await prior(),data=await settings();
        const runner=new Rollouts((await models())[0],data);
        try {
            const {model}=await verified('models/diagnostics/run_0511_corrections/model2.json');
            const {row,teams}=await source(pool,runner,522001,'p2','endgame',model);
            const position=replay(row,teams);
            assert.ok(row.commands.length>=4 && row.screened<=16 && row.commands.some(c=>c.includes('terastallize')));
            for (const c of row.commands) assert.ok(checkWorldChoice(position,row.view,canonical(c),
                {mode:'sample',seed:[1,2,3,4]}).accepted);
            const live=await runner.matched({position},row,44,false,true);
            assert.deepEqual(live,await runner.matched({position},row,44,true,true));
            const lane={check:async()=>{}};
            const stub={matched:async(world,request,seed,reverse,repeat)=>({
                seed,roster:world.roster,branches:request.commands.length+Number(repeat),
                scores:request.commands.map(c=>Number(c===row.commands[2]))})};
            const fresh=()=>({commands:row.commands,panels:[[],[]],attempts:[0,0],retries:{},rejected:{}});
            const state=fresh(),other=fresh();
            const run=(s,save)=>collect(s,row,teams,pool,stub,lane,save);
            await assert.rejects(run(state,async()=>{throw Error('interrupt');}),/interrupt/);
            assert.equal(state.panels[0].length,8);
            assert.ok(await run(state,async()=>{}));
            assert.ok(await run(other,async()=>{}));
            assert.deepEqual(state,other);
        } finally {await runner.close();}
    });


test('only equally sampled outcomes enter action value targets',()=>{
    const {sample}=fixture();
    const before=examples(sample);
    for (const r of sample.panels[1]) r.scores.fill(0);
    for (const r of sample.panels[0].slice(8)) r.scores.fill(0);
    assert.deepEqual(examples(sample),before);
    assert.equal(before[3].y,1);
    assert.equal(concordance([0,1,2],[0,0,1]),1);
    assert.equal(concordance([1,1],[0,1]),0.5);
    assert.equal(concordance([0,1],[0,0]),null);
});
