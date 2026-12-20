'use strict';

const test=require('node:test');
const assert=require('node:assert/strict');
const {opening,prior,positions,sample}=require('./rollout_world');
const {Rollouts}=require('./rollout_pair');
const {agreement,evidence,summarize,sensitivity}=require('./rollout_report');
const {plan}=require('./rollout_pilot');

test('opening observation ends before any accepted decision or future reveal',()=>{
    const request={side:{id:'p2'}};
    const text=[{type:'event',line:'|t:|432'},{type:'request',payload:request},
        {type:'event',line:'|move|p1a: Foo|Protect'},{type:'terminal',reward:1}].map(JSON.stringify).join('\n');
    const view=opening(text);
    assert.deepEqual(view.log,['|t:|']);
    assert.deepEqual(view.request,request);
    assert.equal(view.winner,null);
});

test('matched branches share randomness and reuse identical commands',async()=>{
    const runner=new Rollouts();
    const calls=[];
    runner.branch=async(position,side,command,seed)=>{
        calls.push([command,seed]);
        return {reply:'fixed',score:Number(command==='b'),turns:4};
    };
    const row={commands:['a','b','b'],view:{side:'p2'}};
    const result=await runner.matched({},row,42,true,true);
    assert.deepEqual(calls,[['b',42],['a',42],['a',42]]);
    assert.deepEqual(result.scores,[0,1,1]);
    assert.equal(result.reply,'fixed');
    runner.branch=async(p,s,c)=>({reply:c});
    await assert.rejects(runner.matched({},row,42),/observed root/);
    let trace=0;
    runner.branch=async()=>({reply:'fixed',trace:trace++});
    await assert.rejects(runner.matched({},row,42,false,true),/replay mismatch/);
});

test('independent openings determine the sample size with explicit ties',()=>{
    const rows=Array.from({length:64},(_,i)=>({panels:[1,i<32?1:0]}));
    const result=agreement(rows);
    assert.equal(result.signs.n,32);
    assert.equal(result.oneTied,32);
    assert.equal(result.heldOutGain.value,0.5);
    assert.equal(result.passed,true);
    rows[0].panels=[0,0];
    assert.equal(agreement(rows).passed,false);
    for (const [i,row] of rows.entries()) row.panels=[1,i%2?-1:1];
    assert.equal(agreement(rows).passed,false);
    for (const row of rows) row.panels=[0,0];
    assert.equal(agreement(rows).passed,false);
});

test('incomplete panels and duplicate worlds cannot inflate evidence',()=>{
    const state={commands:['a','b','a'],panels:[0,1].map(k=>Array.from({length:plan.worlds},
        (_,i)=>({roster:k+' '+i,scores:[0,0.5,0],branches:i?2:3})))};
    const result=evidence(state);
    assert.equal(result.paired.value,0.5);
    assert.equal(result.actions[1].win.wins,0);
    state.panels[1][0].roster='0 0';
    assert.throws(()=>evidence(state),/repeated roster/);
    state.panels[1].shift();
    assert.throws(()=>evidence(state),/missing panel/);
    assert.throws(()=>summarize([]),/incomplete pilot/);
});

test('reversing live branch order preserves both outcomes and replay traces',
    {skip:process.env.PORYGON_ROLLOUT_INTEGRATION!=='1'},async()=>{
        const pool=await prior();
        const row=(await positions(pool)).rows.find(r=>r.block>2 && sample(r.view,pool,123).position);
        const world=sample(row.view,pool,123);
        const model=(await require('./search_data').models())[row.lane];
        const data=await require('./forecast_player').settings();
        const runner=new Rollouts(model,data);
        try {
            const first=await runner.matched(world,row,1234,false,true);
            const second=await runner.matched(world,row,1234,true,true);
            assert.deepEqual(first,second);
        } finally {await runner.close();}
    });

test('missing branch sensitivity only covers attempted legal worlds',()=>{
    const state={panels:[[{scores:[0,1]}],[{scores:[0,1]}]],
        rejected:{'choice rejected':2,startup_projection_mismatch:50}};
    assert.deepEqual(sensitivity([state]),[0,1]);
});

test('the report counts independent positions and keeps discarded worlds separate',()=>{
    const states=Array.from({length:plan.positions},(_,i)=>({
        usable:true,key:String(i),side:i%2?'p1':'p2',reference:'loss',commands:['a','b','a'],rejected:{},
        panels:[0,1].map(k=>Array.from({length:plan.worlds},(_,j)=>({
            roster:i+' '+k+' '+j,scores:[1,0,1],branches:j?2:3})))
    }));
    const result=summarize([...states,{usable:false,panels:[[],[]],rejected:{unsupported:2}}]);
    assert.equal(result.examined,plan.positions+1);
    assert.equal(result.repeats,2*plan.positions);
    assert.equal(result.agreement.signs.n,plan.positions);
    assert.equal(result.agreement.heldOutGain.value,0);
    assert.equal(result.teacherGap.value,-1);
    assert.equal(result.rejected.unsupported,2);
});

test('a constant preference gives no evidence of position specific agreement',()=>{
    const rows=Array.from({length:40},()=>({panels:[1,1]}));
    assert.equal(agreement(rows).association.oneSidedP,1);
    for (const row of rows.slice(0,20)) row.panels=[-1,-1];
    assert.ok(agreement(rows).association.oneSidedP<0.0001);
});
