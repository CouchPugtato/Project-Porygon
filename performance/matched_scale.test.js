'use strict';

const test=require('node:test');
const assert=require('node:assert/strict');
const {partition}=require('./contrast_data');
const {orient,match,describe,nested,categories}=require('./matched_pairs');
const {fit,modes,score,update,predict,balanced}=require('./action_attention');
const {scores,summarize,scaling}=require('./matched_scale');

function examples() {
    return Array.from({length:120},(_,i)=>{
        const sign=i%2?1:-1;
        const a=Array(62).fill(0),b=a.slice();
        b[8]=sign;
        b[50]=sign;
        a[25]=-sign;
        return orient({key:'team'+i,actions:[a,b],same:i%3===0,kind:categories[i%6],cost:-sign,
            uncertainty:0.05,challenge:i%4===0,label:{first:sign*0.5,repeat:sign*0.25,audit:sign*0.125}},i%4<2);
    }).map((r,i)=>({...r,lane:i%3}));
}

test('team partitions have independent seeds and fixed sizes',()=>{
    const seeds=new Set();
    for (const [name,n] of Object.entries({validation:120,confirmation:192,add500:500,add1000:1000,add3000:3000})) {
        let count=0;
        for (let i=0;i<3;i++) {
            const {goal,seed}=partition(name,i);
            count+=goal;
            assert.ok(!seeds.has(seed));
            seeds.add(seed);
        }
        assert.equal(count,n);
    }
    assert.throws(()=>partition('fit',1));
});

test('order reversal also reverses outcome and tactical reference',()=>{
    const row={actions:[[1],[2]],cost:0.2,label:{first:0.5,repeat:0.25,audit:-0.125}};
    const a=orient(row,false),b=orient(row,true);
    assert.deepEqual(a.actions,b.actions.slice().reverse());
    assert.equal(a.teacher,-b.teacher);
    assert.deepEqual(scores([a],[0.2],4),scores([b],[-0.2],4));
    const rows=examples();
    assert.equal(summarize(scores(rows,rows.map(r=>r.teacher),1)).gain,0);
});

test('category collapse fails even when candidate order is balanced',()=>{
    const rows=examples(),stats=describe(rows);
    assert.ok(match(stats,stats).passed);
    assert.ok(!match(stats,describe(rows.map(r=>({...r,kind:'tera'})))).passed);
    const flipped=rows.map(r=>({...r,label:{...r.label,repeat:-r.label.repeat}}));
    assert.deepEqual(nested(rows).map(r=>r.key),nested(flipped.reverse()).map(r=>r.key));
});

test('held out labels and identifiers never enter any training mode',()=>{
    const rows=examples();
    const changed=rows.map(r=>({...r,key:'other'+r.key,proposal:0,teacher:0,label:{...r.label,audit:-r.label.audit}}));
    assert.deepEqual(balanced(rows),balanced(changed));
    for (const mode of modes) {
        const model=fit(rows,mode,32);
        assert.deepEqual(fit(changed,mode,32),model);
        const actions=rows[0].actions;
        const gap=predict(model,actions);
        assert.ok(gap*rows[0].label.repeat>0);
        assert.equal(gap,-predict(model,actions.slice().reverse()));
    }
});

test('attention gradients include both the pooled values and the softmax derivative',()=>{
    const model=fit(examples(),'attention',13);
    const x=Array.from({length:model.net.linear.length},(_,i)=>Math.sin(i));
    const before=score(model.net,x);
    const copy=structuredClone(model.net);
    update(copy,before,1);
    for (const [member,row] of [['query',1],['key',2],['value',null],['linear',null]]) {
        const a=row===null?model.net[member]:model.net[member][row];
        const b=row===null?copy[member]:copy[member][row];
        const old=a[3];
        a[3]=old+1e-6;
        const high=score(model.net,x).value;
        a[3]=old-1e-6;
        const low=score(model.net,x).value;
        a[3]=old;
        assert.ok(Math.abs(b[3]-old-(high-low)/2e-6)<1e-7);
    }
});

test('scaling requires independent gains across multiple seeds',()=>{
    const metric=(v)=>({rank:v,independent:v,gain:v,brier:1-v});
    const result=v=>({values:Array(100).fill(metric(v)),seeds:Array(3).fill(metric(v))});
    const a=result(0.5),b=result(0.6);
    assert.equal(scaling(a,b).passed,true);
    b.seeds=[metric(0.7),metric(0.5),metric(0.45)];
    assert.equal(scaling(a,b).passed,false);
});

