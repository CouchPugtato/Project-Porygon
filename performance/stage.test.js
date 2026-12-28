'use strict';

const test=require('node:test');
const assert=require('node:assert/strict');
const {stage,generate,hypotheses,replay,stakes}=require('./stage_world');
const {Rollouts,choiceReason}=require('./rollout_pair');
const {prior}=require('./rollout_world');

test('public turns and losses separate opening middle and late decisions',()=>{
    const log=Array(6).fill('|faint|p1a: Unit 1');
    assert.equal(stage({turn:1,log:[]}), 'opening');
    assert.equal(stage({turn:2,log:log.slice(0,3)}),null);
    assert.equal(stage({turn:4,log:log.slice(0,5)}),'midgame');
    assert.equal(stage({turn:7,log}),'endgame');
    const features=Array(40).fill(0);
    features[35]=0.6;
    const flags=stakes([{x:features,actions:[{switch:{}},{move:{id:'tailwind'}}]}]);
    assert.deepEqual(flags,['knockout','defense','speed']);
});

test('choice errors retain their cause',()=>{
    assert.equal(choiceReason('is trapped'),'trapped');
    assert.equal(choiceReason('needs a target'),'target');
    assert.equal(choiceReason('move is disabled'),'disabled');
});

test('reconstruction matches visible history and rejects altered damage or requests',
    {skip:process.env.PORYGON_ROLLOUT_INTEGRATION!=='1'},async()=>{
        const pool=await prior();
        const model=(await require('./search_data').models())[0];
        const data=await require('./forecast_player').settings();
        const runner=new Rollouts(model,data);
        try {
            const {teams,candidates}=await generate(pool,runner,522001,'p2');
            for (const phase of ['midgame','endgame']) {
                const row=candidates.filter(candidate => candidate.phase === phase)
                    .sort((first, second) => second.flags.length - first.flags.length || first.key.localeCompare(second.key))[0];
                assert.ok(row);
                const position=replay(row,teams);
                assert.ok(position);
                const bad=structuredClone(row);
                const damageIndex=bad.view.log.findIndex(line=>line.startsWith('|-damage|'));
                assert.ok(damageIndex>=0);
                bad.view.log[damageIndex]+=' altered';
                assert.equal(replay(bad,teams),null);
                const changed=structuredClone(row);
                changed.view.request.active[0].moves[0].pp++;
                assert.equal(replay(changed,teams),null);
                const first=hypotheses(row,teams,pool,45);
                assert.deepEqual(first,hypotheses(row,teams,pool,45));
                assert.deepEqual(first.p2,teams.p2);
                const one=await runner.matched({position},row,89,false,true);
                assert.deepEqual(one,await runner.matched({position},row,89,true,true));
            }
        } finally {await runner.close();}
    });
