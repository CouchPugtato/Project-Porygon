'use strict';

const test=require('node:test');
const assert=require('node:assert/strict');
const {start,search,select,allocation}=require('./live_search');
const {reliable,profile}=require('./live_trial');
const {proposal}=require('./live_worlds');
const {prior}=require('./rollout_world');
const {models}=require('./search_data');
const {verified}=require('./native');
const {settings}=require('./forecast_player');
const {PRNG}=require('../external/pokemon-showdown/dist/sim/prng');

const choice={commands:['a','b','c'],scores:[0.3,0.4,0.42]};
const config={seed:123,rollouts:8,check:async()=>{}};

test('screen ties favor the teacher and equivalent alternatives skip search',()=>{
    assert.equal(select([1,1,1]),1);
    assert.equal(allocation({scores:[0.501,0.502,0.503]},32),0);
    assert.equal(allocation(choice,32),32);
    assert.equal(allocation({scores:[0,1,0]},32),8);
});

test('insufficient worlds and elapsed budgets cannot change a choice',async()=>{
    assert.equal(await search([],[],{},choice,config,0,{}),'insufficient worlds');
    assert.equal(await search([{}],[{},{}],{},choice,config,0,{rollouts:0}),'deadline');
});

test('both workers share the same candidate list and use different seeds',async()=>{
    const record={index:1,rollouts:0};
    const seeds=new Set(),keys=[];
    const worker={matched:async(world,row,seed)=>{
        assert.deepEqual(row.commands,choice.commands);
        seeds.add(seed);
        keys.push(world.key);
        return {scores:[0,0,1]};
    }};
    const result=await search([worker,worker],[{key:1},{key:2}],{},choice,config,Infinity,record);
    assert.equal(result,2);
    assert.equal(seeds.size,8);
    assert.deepEqual(keys,[1,2,1,2,1,2,1,2]);
});

test('opening only coverage cannot authorize a competitive rollout comparison',()=>{
    const records=Array.from({length:30},(_,i)=>({turn:i<24?1:2,native:300,worlds:i<24?4:0,eligible:true,
        reason:i<24?'rollout':'insufficient worlds',update:{reasons:{}},ms:10,rollouts:i<24?8:0}));
    const result=profile([{records,confirmed:0,seconds:1}]);
    assert.equal(result.coverage,0.8);
    assert.equal(reliable(result),false);
});

test('new evidence replaces conflicting historical guesses without changing the prior',()=>{
    const entry={base:'Pikachu',set:{moves:['thunderbolt','protect','fakeout','surf'],item:'lightball'}};
    const pool={pool:Array.from({length:20},(_,i)=>({base:String(i),set:{}})),bySpecies:new Map([['pikachu',[entry]]])};
    const facts={opponent:{side:'p2',pokemon:[{key:'p2: Mouse',species:'pikachu',moves:['nuzzle'],
        level:90,gender:'F',item:{last_revealed:'sitrusberry'},ability:'static',tera_type:'water'}]}};
    const sets=proposal(facts,pool,new PRNG('1,2,3,4'));
    assert.equal(sets.length,6);
    assert.equal(sets[0].set.teraType,'Water');
    assert.equal(sets[0].set.item,'sitrusberry');
    assert.equal(sets[0].set.moves[0],'nuzzle');
    assert.equal(entry.set.moves[0],'thunderbolt');
    facts.opponent.pokemon[0].species='absent';
    assert.equal(proposal(facts,pool,new PRNG('1,2,3,4')),null);
});

test('live native search reaches commands beyond the original shortlist',
    {skip:process.env.PORYGON_LIVE_INTEGRATION!=='1'},async()=>{
        const parent=(await models())[0],data=await settings(),pool=await prior();
        const {model}=await verified('models/diagnostics/run_0511_corrections/model2.json');
        const player=await start(parent,data,pool,model,{...config,rollouts:0,decisionMs:3000,
            gameMs:25000,rebuildMs:100,width:1});
        try {
            const game=await player.game(0,null,'native',524000000,2,'tactical');
            assert.equal(game.status,'completed');
            assert.ok(player.records.some(r=>r.native>256 && r.reason==='screen'));
            assert.ok(player.records.every(r=>r.rollouts===0));
        } finally {await player.close();}
    });

