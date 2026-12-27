'use strict';

const test=require('node:test');
const assert=require('node:assert/strict');
const {publicChanges,evidence}=require('./observed_board');
const {verified}=require('./native');
const {root}=require('./decision_audit');
const {WeightedWorlds}=require('./weighted_worlds');
const {validate}=require('./belief_audit');
const {existsSync}=require('node:fs');

test('only a public form of the same species can replace the active form',()=>{
    const lead='|switch|p2a: Mask|Mimikyu, L82, M|100/100';
    const change='|detailschange|p2a: Mask|Mimikyu-Busted, L82, M';
    const view={side:'p1',log:[lead,change]};
    const changes=publicChanges(view);
    assert.equal(changes.forms.get('p2: Mask').form.id,'mimikyubusted');
    assert.deepEqual(changes.log,[lead]);
    assert.deepEqual(view.log,[lead,change]);
    for (const line of ['|-formechange|p2a: Mask|Minior-Meteor','|-transform|p2a: Mask|p1a: Cat',
        '|replace|p2a: Mask|Zoroark','|-endability|p2a: Mask|Disguise']) {
        assert.equal(publicChanges({side:'p1',log:[lead,line]}).log.at(-1),line);
    }
});

test('temporary forms expire on switching and volatile types follow the active entry',()=>{
    const lead='|switch|p2a: Bird|Cramorant, L86, F|100/100';
    const log=[lead,'|-formechange|p2a: Bird|Cramorant-Gorging','|-start|p2a: Bird|typechange|Water/Flying'];
    const changes=publicChanges({side:'p1',log});
    assert.deepEqual(evidence(changes).mons.get('p2: Bird').types,['Water','Flying']);
    assert.equal(publicChanges({side:'p1',log:[...log,lead]}).forms.size,0);
});

test('trace preserves the base ability after the copied ability expires',()=>{
    const lead='|switch|p2b: Gardevoir|Gardevoir, L82, F|100/100';
    const log=[lead,'|-ability|p2b: Gardevoir|Inner Focus|Trace|[from] ability: Trace|[of] p1b: Suicune'];
    const id='p2: Gardevoir';
    assert.equal(publicChanges({side:'p1',log}).abilities.get(id),'innerfocus');
    const back=publicChanges({side:'p1',log:[...log,lead]});
    assert.ok(back.traced.has(id));
    assert.equal(back.abilities.size,0);
});

test('both fainted slot orders and public forms retain playable projections',
    {skip:!existsSync(root+'/97_position.json')},async()=>{
        const pool={...await require('./rollout_world').prior(),rebuild:true};
        for (const i of [2,6,14,22,27,32,67,70,97]) {
            const {result:p}=await verified(root+'/'+i+'_position.json');
            const worlds=new WeightedWorlds(pool,[1,2,3,4]);
            worlds.update(p.view,Infinity);
            assert.equal(worlds.worlds.length,8);
            validate(p.view,worlds.worlds[0],p.commands[0]);
            if (i>=27) {
                const original=new WeightedWorlds({...pool,rebuild:false},[1,2,3,4]);
                assert.equal(original.update(p.view,Infinity).reasons['empty active slot'],1);
            }
        }
    });
