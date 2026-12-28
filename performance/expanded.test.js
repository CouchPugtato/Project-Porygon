'use strict';

const test=require('node:test');
const assert=require('node:assert/strict');
const {canonical,source,rankDamage}=require('./expanded_actions');
const {prior}=require('./rollout_world');
const {Rollouts}=require('./rollout_pair');
const {models}=require('./search_data');
const {verified}=require('./native');
const {settings}=require('./forecast_player');
const {replay}=require('./stage_world');
const {checkWorldChoice}=require('../tools/opening_actions');

test('tera spellings preserve both slots and targets',()=>{
    assert.equal(canonical('/choose move 1 terastallize -2, move 2 1'),'move 1 -2 terastallize, move 2 1');
    assert.equal(canonical('/choose switch 4, move 3 terastallize 2'),'switch 4, move 3 2 terastallize');
    assert.equal(canonical('/choose move 1 1, move 3 terastallize'),'move 1 1, move 3 terastallize');
    const targets=[{hp:1},{hp:1}];
    assert.ok(rankDamage([1.05,0],targets)>rankDamage([0.55,0.5],targets));
});

test('live choices pass native validation and reproduce the same result in reverse order',
    {skip:process.env.PORYGON_ROLLOUT_INTEGRATION!=='1'},async()=>{
        const pool=await prior(),data=await settings();
        const runner=new Rollouts((await models())[0],data);
        try {
            const {model}=await verified('models/diagnostics/run_0511_corrections/model2.json');
            const {row,teams}=await source(pool,runner,522001,'p2','endgame',model);
            const position=replay(row,teams);
            assert.ok(row.commands.length>=4 && row.screened<=16 && row.commands.some(command=>command.includes('terastallize')));
            for (const command of row.commands) assert.ok(checkWorldChoice(position,row.view,canonical(command),
                {mode:'sample',seed:[1,2,3,4]}).accepted);
            const live=await runner.matched({position},row,44,false,true);
            assert.deepEqual(live,await runner.matched({position},row,44,true,true));
        } finally {await runner.close();}
    });
