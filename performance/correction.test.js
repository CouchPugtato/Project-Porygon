'use strict';

const test=require('node:test');
const assert=require('node:assert/strict');
const {select,network,train,review}=require('./correction_model');
const {choices,knockout}=require('./correction_features');
const {screen}=require('./correction_trial');

test('zero output keeps the original sampled action in both modes',()=>{
    const model={net:network(2,4,15),gate:{norm:{mean:[0],scale:[1]},net:network(2,3,5)}};
    for (const gated of [true,false])
        assert.equal(select(model,[[1,0],[1,1],[1,2]],[1],gated),0);
});

test('the confidence gate can reject a high scoring alternative',()=>{
    const model={net:{hidden:[[0,1]],output:[1]},gate:{norm:{mean:[0],scale:[1]},net:network(2,3,5)}};
    assert.equal(select(model,[[1,0],[1,1]],[1],false),1);
    assert.equal(select(model,[[1,0],[1,1]],[1],true),0);
});

test('the correction score learns a supported change and preserves a negative example',()=>{
    const a={x:[[1,0],[1,1]],gate:[1],y:1,scores:[0.1,0.7],switches:[false,true]};
    const b={x:[[1,1],[1,0]],gate:[0],y:0,scores:[0.8,0.1],switches:[false,true]};
    const net=train(Array.from({length:200},(_,i)=>i%2?a:b));
    const metrics=review(net,[a,b],true);
    assert.equal(metrics.exact,1);
    assert.equal(metrics.preserved,1);
    assert.equal(metrics.extraSwitches,0);
});

test('different targets remain different joint commands',()=>{
    const request={side:{pokemon:[]},active:[{moves:[{id:'tackle'}]},{moves:[{id:'protect'}]}]};
    const options=[1,2].map(n=>({command:'/choose move 1 '+n+', move 1',logp:-1}));
    const rows=choices(request,{...options[0],options});
    assert.deepEqual(rows.map(r=>r.index),[-1,1]);
    assert.deepEqual(rows.map(r=>r.actions[0].j),[0,1]);
    assert.equal(knockout(0,1),0);
    assert.equal(knockout(1,0.8),1);
});

test('the scaling gate requires increased strength and stable random play',()=>{
    const results={};
    for (const mode of ['open','gated']) {
        results[mode+'2/tactical']={score:0.55};
        results[mode+'10/tactical']={score:0.60,gain:0.08};
        results[mode+'10/random']={gain:-0.06};
    }
    assert.equal(screen(results)[0].advance,false);
    results['open10/random'].gain=0;
    assert.equal(screen(results)[0].advance,true);
    results['open10/tactical'].score=0.56;
    assert.equal(screen(results)[0].advance,false);
});

test('zero initialization reproduces the native trajectory',{skip:process.env.PORYGON_SEARCH_INTEGRATION!=='1'},async()=>{
    const {Resident}=require('./resident');
    const {Corrected}=require('./correction_player');
    const {models}=require('./search_data');
    const {executable}=require('./correction_data');
    const parent=(await models())[0];
    const workers=[Resident,Corrected].map(Player=>new Player(parent,1,'cpu',null,
        {executable,mixInference:true,audit:trace=>trace.filter(m=>m.type==='decision_accepted').map(m=>m.command)}));
    try {
        await Promise.all(workers.map(w=>w.receive(-1,'ready')));
        workers[1].net={net:network(40,20,513)};
        workers[1].send('residual');
        for (let i=0;i<4;i++) {
            const [base,zero]=await Promise.all(workers.map(w=>w.game(0,null,'native',511000000,i,'random')));
            assert.deepEqual(zero.audit,base.audit);
            assert.deepEqual(zero.result,base.result);
            assert.equal(workers[1].stats.changed,0);
        }
    } finally {await Promise.all(workers.map(w=>w.close()));}
});

test('selection keeps the smaller model when scaling hurts both variants',()=>{
    const {strongest}=require('./correction_trial');
    const report={};
    for (const mode of ['open','gated']) for (const size of [2,10]) {
        report[mode+size+'/random']={score:mode==='open'?0.8:0.9,gain:mode==='open'?-0.1:0};
        report[mode+size+'/tactical']={score:size===2?0.6:0.55};
    }
    assert.equal(strongest(report),'gated2');
});
