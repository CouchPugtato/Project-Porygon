'use strict';

const test=require('node:test');
const assert=require('node:assert/strict');
const {compare}=require('./native');
const {select,flatLabels}=require('./native_fit');
const {opening}=require('./native_examples');
const {better}=require('./opening_search');
const {battleSeeds}=require('../tools/tactical_teacher_smoke');

test('side swaps retain team generation seeds',()=>{
    for (let i=0;i<128;i+=2) {
        const a=battleSeeds(12345,i,true), b=battleSeeds(12345,i+1,true);
        assert.deepEqual(a.players,[...b.players].reverse());
        assert.equal(a.battle,b.battle);
        assert.equal(a.random,b.random);
    }
});

test('native comparison groups complete side pairs and rejects duplicates',()=>{
    const games=Array.from({length:64},(_,index)=>({index,model:5,seed:3,score:index%2,decisions:10}));
    const base=games.map(g=>({...g,score:0}));
    assert.deepEqual(compare(games,base).approximate95,[0.5,0.5]);
    assert.throws(()=>compare(games.slice(1),base.slice(1)));
    assert.throws(()=>compare([...games,...games],[...base,...base]));
    assert.throws(()=>compare(games,[...base].reverse()));
});

test('selection rejects tactical gains with excessive random regression',()=>{
    const profiles=['parent','collapse','improved'].map(name=>({name}));
    const scores={'parent/random':{score:0.9},'parent/tactical':{score:0.5},
        'collapse/random':{score:0.78},'collapse/tactical':{score:0.9},
        'improved/random':{score:0.88},'improved/tactical':{score:0.55}};
    assert.equal(select(scores,profiles).name,'improved');
});

test('resident action indices remain distinct from flat teacher indices',()=>{
    const line=action2=>JSON.stringify({type:'decision_accepted',action2});
    assert.equal(JSON.parse(flatLabels(line(0))).action2,14);
    assert.equal(JSON.parse(flatLabels(line(13))).action2,27);
    assert.equal(JSON.parse(flatLabels(line(-1))).action2,-1);
    assert.throws(()=>flatLabels(line(14)));
});

test('holdout lead identity ignores seat order and levels',()=>{
    const lead=species=>JSON.stringify({type:'request',payload:{side:{pokemon:species.map(details=>({details,active:true}))}}});
    assert.equal(opening(lead(['Lapras, L82','Pikachu, L89'])),opening(lead(['Pikachu, L80','Lapras, L82'])));
});

test('counterfactuals require repeated gains with matching public requests',()=>{
    const pairs=[0,1,2].map(repeat=>[{request:'x',first:'a',repeat,reward:-1},
        {request:'x',first:'b',repeat,reward:repeat===2?-1:1}]);
    assert.ok(better(pairs));
    pairs[1][1].reward=-1;
    assert.ok(!better(pairs));
    pairs[1][1].reward=1;
    pairs[1][0].request='y';
    assert.ok(!better(pairs));
});

test('combined training resumes exactly and optimized updates match the reference',
    {skip:process.env.PORYGON_NATIVE_INTEGRATION!=='1'},async t=>{
        const fs=require('node:fs/promises');
        const os=require('node:os');
        const path=require('node:path');
        const {train}=require('./run');
        const {verified}=require('./native');
        const {dir}=require('./native_fit');
        const {dir:examples}=require('./native_examples');
        const tmp=await fs.mkdtemp(path.join(os.tmpdir(),'native-trial-'));
        t.after(()=>fs.rm(tmp,{recursive:true,force:true}));
        const parent=(await verified(path.join(dir,'selection.json'))).candidate.models[0];
        const config={...require('./trial.json'),decisions:160,trainingSeed:8488183,batch:2,
            snapshotBatches:1,tacticalPercent:0};
        const lane={index:0,wait:0,check:async()=>0};
        const run=(prefix,build,coach,worker=lane)=>train({file:n=>path.join(tmp,prefix+n),
            id:prefix,config,teams:null,options:{executable:path.resolve('build-local',build,'resident.exe'),
                mixInference:true,coach}},parent,worker);
        const old=await run('reference','league');
        const fresh=await run('optimized','native-rl');
        assert.equal(old.model.sha256,fresh.model.sha256);
        const coach={file:path.join(examples,'hard.jsonl'),start:parent.decisions,budget:config.decisions};
        let calls=0;
        await assert.rejects(run('restart','native-rl',coach,{...lane,check:async()=>{
            if (++calls===2) throw Error('pause');
            return 0;
        }}),/pause/);
        const resumed=await run('restart','native-rl',coach);
        const clean=await run('fresh','native-rl',coach);
        assert.equal(resumed.model.sha256,clean.model.sha256);
        assert.notEqual(resumed.model.sha256,old.model.sha256);
        assert.ok(clean.rows[0].imitationWeight>clean.rows.at(-1).imitationWeight);
    });

test('promotion requires independent tactical and direct evidence',()=>{
    const {verdict,headToHead}=require('./native_audit');
    const rows=Array.from({length:128},(_,i)=>({lane:0,index:Math.floor(i/2),reverse:i%2,score:i%4===0?0:1,confirmed:0}));
    const direct=headToHead(rows);
    assert.equal(direct.score,0.75);
    assert.throws(()=>headToHead(rows.slice(1)));
    assert.throws(()=>headToHead([...rows,rows[0]]));
    const champion={name:'old'},challenger={name:'test'};
    const report={'test/random':{score:0.92,gain:0},'test/tactical':{score:0.55,gain:0.08,approximate95:[0.01,0.15]}};
    assert.equal(verdict(champion,challenger,report,report,direct).retained,challenger);
    report['test/tactical'].approximate95[0]=-0.01;
    assert.equal(verdict(champion,challenger,report,report,direct).retained,champion);
});
