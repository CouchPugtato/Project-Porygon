'use strict';

const test=require('node:test');
const assert=require('node:assert/strict');
const {createFixture}=require('../tools/fixtures/position_simulator');
const {playerObservation}=require('../tools/position_simulator');
const {category,calibrate,integrate,attribution,prepare}=require('./interventions');
const {problem,qualifies}=require('./intervention_trial');
const {grade,summary,gate}=require('./intervention_benchmark');

test('decision labels separate target changes from move and tera changes',()=>{
    const request={active:[{moves:[{id:'protect'},{id:'helpinghand'}]},{moves:[{id:'tackle'}]}]};
    assert.equal(category(request,'move 1, move 1 2'),'protection');
    assert.equal(category(request,'move 2, move 1 2'),'support');
    assert.equal(category(request,'move 2, move 1 2','move 2, move 1 1'),'targeting');
    assert.equal(category(request,'switch 4, move 1 1'),'switch');
    assert.equal(category(request,'move 1, move 1 terastallize 1'),'tera');
    const view={phase:'switch',side:'p1',request:{side:{pokemon:[{condition:'1/2'},{condition:'0 fnt'}]}},
        log:['|faint|p1a: A','|faint|p2a: B']};
    const record=attribution(view,'switch 3','switch 3','switch 3',{});
    assert.equal(record.phase,'late');
    assert.equal(record.us,1);
    assert.equal(record.them,5);
    assert.equal(record.forced,true);
});

test('sparse calibration bins shrink toward even odds and ignore ties',()=>{
    const bins=calibrate([1,0,1,-1].map(first=>({first,gap:0.12,spread:0.04})));
    assert.equal(bins[1].n,3);
    assert.equal(bins[1].probability,7/13);
    assert.equal(bins[3].probability,0.5);
});

test('an outside proposal needs a complete forecast and preserves the five original choices',()=>{
    const battle=createFixture();
    try {
        const view=playerObservation(battle,'p1');
        const {train}=require('./preference_model');
        const {actionInput}=require('./preference_features');
        const commands=['move 1 1, move 1 2','move 1 2, move 1 2','move 1 1, move 1 1',
            'move 1 2, move 1 1','move 1 1, move 2','switch 3, move 1 2','switch 3, move 1 1'];
        const rows=commands.map((command,i)=>({command,x:Array(20).fill(0),score:0.1*i}));
        const actions=[rows[0],rows[5]].map(r=>actionInput(view,r.command,r.x));
        const preference=train(Array.from({length:64},(_,i)=>({actions:i%2?actions:actions.slice().reverse(),
            label:{first:i%2?1:-1,repeat:i%2?1:-1,confirmed:true}})),'curriculum');
        const config={integration:'moderate',preference,calibration:calibrate([])};
        const chosen=rows.slice(0,5);
        let calls=0;
        const finish=prepare(view,config,true)(rows,new Set(chosen),()=>{calls++;return 0.6;});
        const result=finish(chosen);
        assert.equal(calls,2);
        assert.equal(result.count,7);
        assert.deepEqual(result.shortlist,commands.slice(0,5));
        assert.equal(result.source,'generated');
        assert.equal(result.alternative,5);
    } finally {battle.destroy();}
});

test('additional influence requires an evaluated recommendation and a close rollout',()=>{
    const proposal={adaptive:true,override:true,alternative:5,gap:0.19,spread:0.01,confidence:0.8,cost:0.02};
    const decision={choice:0,n:4,means:[0.6,0.59]};
    assert.equal(integrate(decision,[2,5],proposal,2),1);
    assert.equal(integrate(decision,[2,4],proposal,2),0);
    assert.equal(integrate({...decision,n:2},[2,5],proposal,2),0);
    assert.equal(integrate({...decision,means:[0.6,0.5]},[2,5],proposal,2),0);
});

test('panel two independently grades missed opportunities and rejects harmful interventions',()=>{
    const row={index:0,simulated:['a','b'],previous:'a',tactical:'a',proposed:'b',intervention:true,
        detail:{accepted:true,played:'b'},preference:{override:true,source:'generated',shortlist:['a'],screened:['a']}};
    const sample=problem([{}],[row],1);
    const first={means:[0.2,0.8]};
    const bad=grade(row,sample,first,{means:[0.8,0.2]});
    const good=grade(row,sample,first,first);
    const stats=summary([{grade:bad},{grade:good},{invalid:'invalid'}]);
    assert.equal(stats.invalid,1);
    assert.equal(stats.groups.extra.opportunities,1);
    assert.equal(stats.groups.extra.shortlistRecall,0);
    const report={reliable:true,stats:{reasons:{},p95Ms:300},scores:{previous:{score:0.51,games:384,approximate95:[0.46,0.56]},
        random:{games:192,score:0.94}},attribution:{all:{n:1000,accepted:40,extra:32}}};
    assert.ok(qualifies(report));
    assert.equal(gate(report,summary(Array(100).fill({grade:bad}))),false);
    assert.equal(gate(report,summary(Array(100).fill({grade:good}))),true);
});

test('a capacity pause interrupts only the active game and preserves real errors',async()=>{
    const {battleCapacity}=require('./intervention_trial');
    const deadline=Date.now()+10000;
    const paused={waitForCapacity:async active=>{
        assert.equal(active(),true);
        return active();
    }};
    await assert.rejects(battleCapacity(paused,deadline),/intervention capacity pause/);
    await battleCapacity({waitForCapacity:async active=>{assert.ok(active());}},deadline);
    await assert.rejects(battleCapacity({waitForCapacity:async()=>{throw Error('missing telemetry');}},deadline),
        /missing telemetry/);
    await assert.rejects(battleCapacity({waitForCapacity:async active=>active()},0),/deadline reached/);
});
