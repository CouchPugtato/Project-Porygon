'use strict';

const test=require('node:test');
const assert=require('node:assert/strict');
const {evidence,interaction}=require('./contrast_data');

test('repeat panels distinguish sparse effects from conflicting results',()=>{
    const sample=outcomes=>evidence(outcomes.map(outcome=>({scores:[Number(outcome<0),Number(outcome>0)]})));
    assert.equal(sample([0,0,0,0,1,0,0,0]).repeat,true);
    assert.equal(sample([1,-1,1,-1,1,-1,1,0]).repeat,false);
    assert.equal(sample([0,0,0,0,0,0,0,0]).repeat,false);
});

test('late game interactions preserve the original features',()=>{
    const features=Array(62).fill(1);
    const request={side:{pokemon:Array(6).fill({condition:'5/8'})}};
    const firstInteraction=interaction(features,{request},'switch 3, switch 4');
    request.side.pokemon=request.side.pokemon.slice(0,2);
    const secondInteraction=interaction(features,{request},'switch 3, switch 4');
    assert.deepEqual(firstInteraction.slice(0,62),features);
    assert.notDeepEqual(firstInteraction,secondInteraction);
});
