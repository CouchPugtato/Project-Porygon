'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const {PRNG} = require('../external/pokemon-showdown/dist/sim/prng');
const {decisionCases} = require('./fixtures/decision_quality');
const {createHybridFixture} = require('./fixtures/hybrid_cycle');
const {playerObservation, capturePosition} = require('./position_simulator');
const {checkWorldChoice} = require('./opening_actions');
const {decisionActions} = require('./planner_actions');
const {rankResponses} = require('./planner_responses');
const rng = () => new PRNG('1,2,3,4');

test('two replies retain the immediate knockout threat and both active targets', () => {
    for (const entry of decisionCases().filter(entry => entry.skill === 'speed_and_priority')) {
        const battle = entry.create();
        try {
            const view = playerObservation(battle, 'p2'), original = structuredClone(view);
            const result = rankResponses(view, 2, rng());
            assert(result.commands.includes(entry.response));
            for (const feature of ['target_1', 'target_2', 'potential_ko_1'])
                assert(result.coverage.covered.includes(feature));
            assert.equal(result.commands.length, 2);
            assert.deepEqual(view, original);
            assert.deepEqual(rankResponses(view, 2, rng()), result);
        } finally { battle.destroy(); }
    }
});

test('spread attack reply includes the attacking partner rather than reserving a switch', () => {
    const entry = decisionCases().find(entry => entry.skill === 'tera'), battle = entry.create();
    try {
        const result = rankResponses(playerObservation(battle, 'p2'), 2, rng());
        assert(result.commands.includes(entry.response));
        assert(result.coverage.covered.includes('spread'));
    } finally { battle.destroy(); }
});

test('priority coverage shares a bounded legal pool with ordinary attacks', () => {
    const battle = createHybridFixture({changeTeams: teams => {
        Object.assign(teams[1][0], {species: 'Dragonite', ability: 'Inner Focus',
            moves: ['extremespeed', 'dragonclaw', 'surf', 'protect']});
        teams[1][1].moves = ['protect'];
    }});
    try {
        const view = playerObservation(battle, 'p2'), before = capturePosition(battle, 'fixture').state_json;
        const result = rankResponses(view, 4, rng());
        for (const feature of ['priority', 'spread', 'target_1', 'target_2'])
            assert(result.coverage.covered.includes(feature), feature);
        const legal = new Set(decisionActions(view).turns.map(turn => turn.command));
        assert.equal(new Set(result.commands).size, 4);
        for (const command of result.commands) {
            assert(legal.has(command));
            assert(checkWorldChoice(capturePosition(battle, 'fixture'), view, command,
                {mode: 'sample', seed: [1, 2, 3, 4]}).accepted);
        }
        assert.equal(capturePosition(battle, 'fixture').state_json, before);
    } finally { battle.destroy(); }
});

test('unrevealed opposing stats moves and items cannot change response proposals', () => {
    const a = createHybridFixture(), b = createHybridFixture({changeTeams: teams => {
        teams[0][0].evs.hp = 128; teams[0][0].moves = ['surf']; teams[0][0].item = 'leftovers';
    }});
    try {
        const first = playerObservation(a, 'p2'), second = playerObservation(b, 'p2');
        assert.deepEqual(first, second);
        assert.deepEqual(rankResponses(first, 2, rng()), rankResponses(second, 2, rng()));
        assert.throws(() => rankResponses(first, 9, rng()), /1\.\.8/);
    } finally { a.destroy(); b.destroy(); }
});
