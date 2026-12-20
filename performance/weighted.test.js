'use strict';

const assert=require('node:assert/strict');
const test=require('node:test');
const {Battle,Dex}=require('../external/pokemon-showdown/dist/sim');
const {PRNG}=require('../external/pokemon-showdown/dist/sim/prng');
const {FORMAT,playerObservation,restorePosition}=require('../tools/position_simulator');
const {seedTuple}=require('../tools/counterfactual_rollout');
const {observeBeliefs}=require('../tools/belief_state');
const {createFixture}=require('../tools/fixtures/position_simulator');
const {WeightedWorlds,consistent,complete}=require('./weighted_worlds');
const {splitLog,hpFor,evidence,Unsupported}=require('./observed_board');
const {choose,weightedSearch}=require('./weighted_search');
const {grade,summary}=require('./belief_audit');

test('private health stays on the owner side of the split',()=>{
    const line='|-damage|p1a: A|330/331 brn';
    assert.deepEqual(splitLog({side:'p1',log:[line]}),['|split|p1',line,'|-damage|p1a: A|99/100 brn']);
    const rng=new PRNG([1,2,3,4]);
    for (let hp=1;hp<=331;hp++) {
        const display=n=>n===331?100:Math.min(99,Math.ceil(n*100/331));
        assert.equal(display(hpFor(display(hp)+'/100',331,rng)),display(hp));
    }
    assert.throws(()=>hpFor('30/100',1,rng),Unsupported);
});

test('trace and absorbed damage leave the other player ability alone',()=>{
    const battle=createFixture();
    try {
        const view=playerObservation(battle,'p1');
        const who=view.log.find(l=>l.startsWith('|switch|p2a:')).split('|')[2];
        view.log.push('|-ability|p1a: A|Static|[from] ability: Trace|[of] '+who,
            '|-heal|p1a: A|100/110|[from] ability: Volt Absorb|[of] '+who);
        assert.equal(observeBeliefs(view).opponent.pokemon.find(p=>p.active_slots.includes('a')).ability,null);
    } finally {battle.destroy();}
});

test('stat boosts end on public expiration and reset on switching',()=>{
    const view={side:'p1',log:['|switch|p1a: A|Iron Hands|200/200','|-activate|p1a: A|ability: Quark Drive|[fromitem]',
        '|-start|p1a: A|quarkdriveatk','|-boost|p1a: A|atk|2']};
    const read=()=>evidence(view).mons.get('p1: A');
    assert.equal(read().stat,'atk');
    assert.equal(read().booster,'quarkdrive');
    assert.ok(read().volatile.has('quarkdrive'));
    view.log.push('|-end|p1a: A|Quark Drive');
    assert.equal(read().volatile.size,0);
    view.log.push('|switch|p1b: A|Iron Hands|200/200');
    assert.deepEqual(read().boosts,{});
});

test('known moves and consumed items constrain proposed sets',()=>{
    const set={species:'Snorlax',level:80,moves:['rest'],item:'Sitrus Berry'};
    const mon={species:'snorlax',level:80,moves:['rest'],item:{current:'',last_revealed:'sitrusberry'}};
    assert.ok(consistent(set,mon));
    assert.ok(!consistent({...set,item:'Leftovers'},mon));
    assert.ok(!consistent({...set,moves:['crunch']},mon));
});

test('small or uncertain gains keep the reference action',async()=>{
    const rows=Array.from({length:4},()=>({scores:[0.45,0.55],weight:1}));
    assert.equal(choose(rows,0).choice,1);
    rows[0].weight=20;
    assert.equal(choose(rows,0).choice,0);
    rows[0]={scores:[0.6,0.4],weight:1};
    assert.equal(choose(rows,0).choice,0);
    assert.equal(await weightedSearch([],{worlds:[]}), 'weak evidence');
});

test('hidden forecasts grade only requested attributes and audits require later coverage',()=>{
    const result=grade([{key:'a',move:'rest'}],[{ident:'a',moves:['rest']}]);
    assert.deepEqual(result.move,{n:1,hits:1});
    assert.equal(result.item.n,0);
    const games=Array.from({length:100},()=>({rows:[{validated:8,ready:true,turn:1}],hidden:result}));
    assert.equal(summary(games).passed,false);
});

test('a missing historical species gets a legal set consistent with its observed moves',()=>{
    const battle=createFixture();
    try {
        const facts=observeBeliefs(playerObservation(battle,'p1'));
        const mon=facts.opponent.pokemon.find(p=>p.species==='snorlax');
        mon.moves=['rest'];
        const pool=['Pikachu','Clefable','Charizard','Dragonite','Azumarill','Arcanine'].map(base=>({
            base,set:{species:base,level:80,moves:['protect'],ability:Object.values(Dex.species.get(base).abilities)[0]}
        }));
        const sample=()=>complete(facts,{pool,bySpecies:new Map()},new PRNG([4,5,6,7]));
        const result=sample();
        assert.deepEqual(result,sample());
        assert.equal(result.length,6);
        const target=result.find(r=>r.key===mon.key);
        assert.ok(consistent(target.set,mon));
        assert.ok(!require('../tools/hypothesis_legality').validateHypotheticalSet(structuredClone(target.set)));
    } finally {battle.destroy();}
});

test('confirmation requires an improvement and breaks score ties by cost',()=>{
    const {finalist}=require('./live_trial');
    const report=(rollouts,score,reliable=true)=>({plan:{rollouts},scores:{screen:{score}},reliable});
    assert.throws(()=>finalist([report(4,0.5),report(8,0.6,false)]));
    assert.equal(finalist([report(16,0.55),report(4,0.55),report(8,0.51)]),4);
});

test('matched search respects the deadline and returns the original option index',async()=>{
    const record={index:0},config={seed:12,rollouts:4,check:async()=>{}};
    const beliefs={worlds:Array.from({length:4},()=>({weight:0.25})),stats:{effective:4}};
    const options={commands:['a','b','c'],scores:[0.35,0.4,0.42]};
    const battle=createFixture();
    try {
        const view=playerObservation(battle,'p1');
        const runner={matched:async(world,row)=>{
            assert.deepEqual(row.commands,['c','b','a']);
            return {scores:[0.4,0.6,0.3]};
        }};
        const run=deadline=>weightedSearch([runner],beliefs,view,options,config,deadline,record,2);
        assert.equal(await run(0),'deadline');
        assert.equal(await run(Infinity),1);
        assert.equal(record.rollouts,4);
    } finally {battle.destroy();}
});

function compare(battle,sample) {
    for (const k of ['terrain','weather']) assert.equal(sample.field[k],battle.field[k]);
    for (const id of ['p1','p2']) {
        assert.deepEqual(Object.keys(sample[id].sideConditions).sort(),Object.keys(battle[id].sideConditions).sort());
        assert.equal(sample[id].pokemonLeft,battle[id].pokemonLeft);
        for (const i of [0,1]) {
            const p=sample[id].active[i],q=battle[id].active[i];
            for (const k of ['boosts','status','terastallized','activeTurns']) assert.deepEqual(p[k],q[k]);
            const display=id==='p1'?'secret':'shared';
            assert.equal(p.getHealth()[display],q.getHealth()[display]);
        }
    }
}

test('independent simulated battles agree on public board state before rollout',
    {skip:!process.env.PORYGON_BELIEF_INTEGRATION},async()=>{
        const pool=await require('./rollout_world').prior();
        let admitted=0,total=0;
        for (let j=0;j<12;j++) {
            const worlds=new WeightedWorlds(pool,seedTuple(753,j,5));
            const battle=new Battle({formatid:FORMAT,seed:seedTuple(333,j,1),
                p1:{name:'one',seed:seedTuple(333,j,2)},p2:{name:'two',seed:seedTuple(333,j,3)}});
            try {
                for (let i=0;i<24&&!battle.ended;i++) {
                    const view=playerObservation(battle,'p1');
                    if (view.phase==='move' && battle.sides.every(s=>s.active.every(p=>p.hp))) {
                        total++;
                        const stats=worlds.update(view,performance.now()+500);
                        assert.equal(worlds.update(view,0),stats);
                        if (worlds.worlds.length) {
                            admitted++;
                            const sample=restorePosition(worlds.worlds[0].position,{mode:'sample',seed:[1,2,3,4]});
                            try {
                                compare(battle,sample);
                                sample.makeChoices();
                            } finally {sample.destroy();}
                        }
                    }
                    battle.makeChoices();
                }
            } finally {battle.destroy();}
        }
        assert.ok(total>=150 && admitted/total>=0.90);
    });

