'use strict';

const test=require('node:test');
const assert=require('node:assert/strict');
const {evidence,interaction}=require('./contrast_data');
const {nested,fit,predict,improvement,metrics}=require('./contrast_scale');

function examples() {
    return Array.from({length:80},(_,i)=>{
        const sign=i%2?1:-1;
        return {lane:i%3,key:String(i),challenge:i%5===0,kind:i%4?'tera':'attack',uncertainty:0.125,
            actions:[[0], [sign]],enhanced:[[0,0],[sign,sign*0.5]],
            label:{confirmed:true,first:sign*0.5,repeat:sign*0.25,audit:sign*0.125}};
    });
}

test('repeat panels distinguish sparse effects from conflicting results',()=>{
    const sample=xs=>evidence(xs.map(x=>({scores:[Number(x<0),Number(x>0)]})));
    assert.equal(sample([0,0,0,0,1,0,0,0]).repeat,true);
    assert.equal(sample([1,-1,1,-1,1,-1,1,0]).repeat,false);
    assert.equal(sample([0,0,0,0,0,0,0,0]).repeat,false);
});

test('nested training subsets are stable under reorder and never duplicate examples',()=>{
    const rows=examples();
    const ordered=nested(rows);
    assert.equal(new Set(ordered).size,rows.length);
    assert.equal(ordered.slice(0,40).length,40);
    assert.deepEqual(ordered,nested(rows.slice().reverse()));
});

test('independent panel outcomes cannot change the fitted policy',()=>{
    const rows=examples();
    for (const mode of ['base','interaction']) {
        const model=fit(rows,mode);
        const flipped=rows.map(r=>({...r,label:{...r.label,audit:-r.label.audit}}));
        assert.deepEqual(fit(flipped,mode),model);
        const scores=predict(model,rows,mode);
        assert.equal(metrics(rows,scores,4).verified.rate,1);
        assert.equal(improvement(rows,scores,scores).passed,false);
        assert.equal(improvement(rows,scores.map(x=>-x),scores).passed,true);
        assert.equal(improvement(flipped,scores.map(x=>-x),scores).passed,false);
    }
});

test('late game interactions preserve the original features',()=>{
    const x=Array(62).fill(1);
    const request={side:{pokemon:Array(6).fill({condition:'5/8'})}};
    const a=interaction(x,{request},'switch 3, switch 4');
    request.side.pokemon=request.side.pokemon.slice(0,2);
    const b=interaction(x,{request},'switch 3, switch 4');
    assert.deepEqual(a.slice(0,62),x);
    assert.notDeepEqual(a,b);
});
