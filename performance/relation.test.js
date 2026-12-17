'use strict';

const test=require('node:test');
const assert=require('node:assert/strict');
const {initialize,blank,forward,backward,inference,train}=require('./relation_model');
const {assess,verdict}=require('./relation_trial');
const {outcomes}=require('./relation_data');

function candidate(seed) {
    const x=Array.from({length:40},(_,i)=>Math.sin(i+seed));
    const edges=Array.from({length:6},(_,j)=>Array.from({length:34},(_,i)=>
        i===1?Number(j%3===0):i===2?Number(j%3===1):Math.cos(seed+j*3+i)));
    return {x,edges};
}

test('all new policy outputs start neutral',()=>{
    const row={candidates:[candidate(1),candidate(2)]};
    assert.deepEqual(inference(initialize(),row),{p:0.5,choice:0});
});

test('cross attention gradients match finite differences for all weight groups',()=>{
    const model=initialize(),c=candidate(1),g=blank(model.w);
    const dy=[0.3,-0.4,0.02,0.2,-0.03];
    model.w.output=model.w.output.map((_,j)=>Math.sin(j)*0.3);
    const loss=()=>forward(model,c).out.reduce((s,v,i)=>s+v*dy[i],0);
    backward(model,g,forward(model,c),dy);
    for (const [key,vector] of Object.entries(g)) {
        let j=0;
        for (let i=1;i<vector.length;i++) if (Math.abs(vector[i])>Math.abs(vector[j])) j=i;
        assert.ok(Math.abs(vector[j])>1e-8,key);
        const w=model.w[key],old=w[j],eps=1e-5;
        w[j]=old+eps;
        const upper=loss();
        w[j]=old-eps;
        const lower=loss();
        w[j]=old;
        assert.ok(Math.abs(vector[j]-(upper-lower)/(2*eps))<1e-7,key);
    }
});

test('relationship attention normalizes across both actors and ignores storage order',()=>{
    const model=initialize(),c=candidate(3);
    const a=forward(model,c);
    assert.ok(Math.abs(a.edges.reduce((s,e)=>s+e.mass,0)-1)<1e-12);
    const b=forward(model,{...c,edges:c.edges.slice().reverse()});
    assert.ok(a.h.every((v,i)=>Math.abs(v-b.h[i])<1e-12));
});

test('public outcomes omit the opponent target when no target was seen',()=>{
    assert.deepEqual(outcomes(['|move|p1a: A|Protect|p1a: A'],'p1'),[0,1,null]);
    assert.deepEqual(outcomes(['|move|p2a: B|Tackle|p1b: C','|-damage|p1b: C|0 fnt','|faint|p1b: C'],'p1'),[1,0,0]);
});

test('training restores the best validation epoch and does not use outcome labels during inference',()=>{
    const a={candidates:[candidate(1),candidate(2)],aux:[1,1,null],scores:[0.2,0.8],y:1};
    const b={candidates:[candidate(2),candidate(1)],aux:[0,1,1],scores:[0.9,0.1],y:0};
    const result=train(Array.from({length:256},(_,i)=>i%2?a:b),[a,b]);
    assert.ok(result.epoch>0);
    assert.equal(result.curve[result.epoch].loss,Math.min(...result.curve.map(r=>r.loss)));
    assert.equal(inference(result.model,a).choice,1);
    assert.equal(inference(result.model,b).choice,0);
    assert.deepEqual(inference(result.model,a),inference(result.model,{candidates:a.candidates}));
});

test('scaling requires a gain over smaller fits with no large random regression',()=>{
    const r={};
    for (const [name,score] of [['full2',0.51],['full5',0.55],['full10',0.6]]) {
        r[name+'/tactical']={score,gain:score-0.5};
        r[name+'/random']={score:0.9,gain:0};
    }
    const check=()=>assess(r,['full2','full5','full10']);
    assert.ok(check().advance);
    r['full10/random'].gain=-0.06;
    assert.equal(check().advance,false);
    assert.equal(check().selected,'full5');
});

test('an inconclusive tactical interval prevents promotion',()=>{
    const r={'student/parent':{approximate95:[0.55,0.68]},'student/tactical':{approximate95:[-0.01,0.08]},
        'student/random':{gain:0},'student/residual':{approximate95:[0.46,0.54]},'combined/teacher':{approximate95:[0.45,0.55]}};
    assert.equal(verdict(r).improved,false);
});

test('zero initialized attention preserves sampled legal commands',{skip:process.env.PORYGON_SEARCH_INTEGRATION!=='1'},async()=>{
    const {models}=require('./search_data');
    const {Resident}=require('./resident');
    const {executable}=require('./relation_data');
    const {Relational}=require('./relation_player');
    const parent=(await models())[0];
    const workers=[Resident,Relational].map(Player=>new Player(parent,1,'cpu',null,
        {executable,mixInference:true,audit:trace=>trace.filter(e=>e.type==='decision_accepted').map(e=>e.command)}));
    try {
        await Promise.all(workers.map(w=>w.receive(-1,'ready')));
        workers[1].net=initialize();
        workers[1].send('relations');
        for (let i=0;i<4;i++) {
            const [a,b]=await Promise.all(workers.map(w=>w.game(0,null,'native',516000000,i,'random')));
            assert.deepEqual(a.audit,b.audit);
            assert.deepEqual(a.result,b.result);
        }
    } finally {await Promise.all(workers.map(w=>w.close()));}
});
