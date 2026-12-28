'use strict';

const test=require('node:test');
const assert=require('node:assert/strict');
const {select,network,train,review}=require('./correction_model');
const {choices,knockout}=require('./correction_features');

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
    const positiveExample={x:[[1,0],[1,1]],gate:[1],y:1,scores:[0.1,0.7],switches:[false,true]};
    const negativeExample={x:[[1,1],[1,0]],gate:[0],y:0,scores:[0.8,0.1],switches:[false,true]};
    const network=train(Array.from({length:200},(_,index)=>index%2?positiveExample:negativeExample));
    const metrics=review(network,[positiveExample,negativeExample],true);
    assert.equal(metrics.exact,1);
    assert.equal(metrics.preserved,1);
    assert.equal(metrics.extraSwitches,0);
});

test('different targets remain different joint commands',()=>{
    const request={side:{pokemon:[]},active:[{moves:[{id:'tackle'}]},{moves:[{id:'protect'}]}]};
    const options=[1,2].map(target=>({command:'/choose move 1 '+target+', move 1',logp:-1}));
    const rows=choices(request,{...options[0],options});
    assert.deepEqual(rows.map(row=>row.index),[-1,1]);
    assert.deepEqual(rows.map(row=>row.actions[0].j),[0,1]);
    assert.equal(knockout(0,1),0);
    assert.equal(knockout(1,0.8),1);
});
