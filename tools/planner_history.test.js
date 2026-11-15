'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const {createHybridFixture} = require('./fixtures/hybrid_cycle');
const {capturePosition, advancePosition, playerObservation, restorePosition} = require('./position_simulator');
const {observedResponses, queuedEvidence} = require('./planner_beliefs');
const {repairConditionedHistory} = require('./planner_history');
const {replayStep, chanceVariants} = require('./planner_chance');

const SEED = [388, 1, 2, 3];

test('queued command evidence uses only already recorded events before the next turn marker', () => {
    const before = {phase: 'move', turn: 1, log: ['opening']};
    const pivot = {phase: 'switch', turn: 1, log: ['opening', 'pivot']};
    const after = {phase: 'move', turn: 2, log: ['opening', 'pivot', 'replacement', 'queued move', '|turn|2', 'next choice']};
    const observations = [before, pivot, after], original = structuredClone(observations);
    assert.deepEqual(queuedEvidence(observations.slice(0, 2), 0), []);
    assert.deepEqual(queuedEvidence(observations, 0), ['replacement', 'queued move']);
    assert.deepEqual(queuedEvidence(observations, 1), []);
    assert.deepEqual(observations, original);
});

test('replacement inference ignores moves resumed from an earlier queued command', () => {
    const battle = createHybridFixture({prepare: battle => {
        battle.field.addPseudoWeather('trickroom', battle.p2.active[1]); battle.makeRequest('move');
    }});
    try {
        const first = advancePosition(capturePosition(battle, 'fixture'),
            {p1: 'move 1 1, move 4 -1', p2: 'move 3, move 3'}, {mode: 'sample', seed: SEED});
        assert.equal(first.phase, 'switch');
        const command = 'pass, switch 3';
        const last = advancePosition(first.position, {p1: command}, {mode: 'sample', seed: SEED});
        assert(last.observations.p2.log.slice(first.observations.p2.log.length)
            .some(line => line.startsWith('|move|p1a: Pikachu|')));
        const branch = restorePosition(first.position, {mode: 'sample', seed: SEED});
        try {
            assert.deepEqual(observedResponses(branch, first.observations.p2, last.observations.p2), [command]);
        } finally { branch.destroy(); }
    } finally { battle.destroy(); }
});

test('a queued opponent target can be revised only by replaying both sides of a pivot from the opening', async () => {
    const battle = createHybridFixture();
    try {
        const opening = capturePosition(battle, 'fixture'), before = playerObservation(battle, 'p1');
        const choices = {p1: 'switch 3, move 4 2', p2: 'move 1 -2, switch 3'};
        const first = advancePosition(opening, choices, {mode: 'sample', seed: SEED});
        const wrongChoices = {...choices, p2: 'move 1 1, switch 3'};
        const wrong = advancePosition(opening, wrongChoices, {mode: 'sample', seed: SEED});
        assert.deepEqual(first.observations.p1, wrong.observations.p1);
        const replacement = {p1: 'pass, switch 3'};
        const last = advancePosition(first.position, replacement, {mode: 'sample', seed: SEED});
        assert.notDeepEqual(advancePosition(wrong.position, replacement, {mode: 'sample', seed: SEED}).observations.p1,
            last.observations.p1);
        const path = {opening, steps: [{seed: SEED, choices: wrongChoices}]};
        const history = {observations: [before, first.observations.p1, last.observations.p1],
            own_choices: [choices.p1, replacement.p1]};
        const original = structuredClone({path, history});
        let nodes = 0;
        const result = await repairConditionedHistory(path, history, SEED,
            {available: () => nodes < 4096, consume: () => ++nodes});
        assert(result.supported, JSON.stringify({reason: result.reason, nodes, backtracks: result.backtracks}));
        assert.equal(result.witnesses[0].steps[0].choices.p2, choices.p2);
        assert.equal(result.native_seed_witness, false);
        let position = result.witnesses[0].opening;
        for (const [index, step] of result.witnesses[0].steps.entries()) {
            const next = replayStep(position, step);
            assert.deepEqual(next.observations.p1, history.observations[index + 1]); position = next.position;
        }
        assert.deepEqual({path, history}, original);
        history.observations[1].request.side.pokemon[0].condition = '999/999'; nodes = 0;
        const corrupt = await repairConditionedHistory(path, history, SEED,
            {available: () => nodes < 128, consume: () => ++nodes});
        assert.equal(corrupt.supported, false); assert.deepEqual(corrupt.witnesses, []);
    } finally { battle.destroy(); }
});

test('later drain healing resolves hidden hp alternatives without changing an earlier percentage display', async () => {
    const battle = createHybridFixture({changeTeams: teams => {
        [teams[0][0], teams[0][2]] = [teams[0][2], teams[0][0]];
    }, prepare: battle => {
        battle.damage(100, battle.p1.active[0]);
        battle.damage(battle.p2.active[0].hp - 65, battle.p2.active[0]);
        battle.makeRequest('move');
    }});
    try {
        const opening = capturePosition(battle, 'fixture'), before = playerObservation(battle, 'p1');
        const firstChoices = {p1: 'move 1 1, move 2', p2: 'move 3, move 3'};
        const groups = new Map();
        let pair;
        for (let index = 1; index < 128 && !pair; ++index) {
            const seed = [394, index, 3, 4];
            const next = advancePosition(opening, firstChoices, {mode: 'sample', seed});
            const hp = JSON.parse(next.position.state_json).sides[1].pokemon[0].hp;
            const key = JSON.stringify(next.observations.p1), prior = groups.get(key);
            if (prior && Math.round(prior.hp / 2) !== Math.round(hp / 2)) pair = [prior, {seed, next, hp}];
            else groups.set(key, {seed, next, hp});
        }
        assert(pair, 'fixture should contain multiple exact hp values behind one public percentage');
        const [actual, hypothesis] = pair;
        let variantNodes = 0;
        const variants = chanceVariants(opening, {seed: hypothesis.seed, choices: firstChoices},
            hypothesis.next.observations.p1,
            {available: () => variantNodes < 256, consume: () => ++variantNodes}, 8,
            position => JSON.parse(position.state_json).sides[1].pokemon[0].hp !== hypothesis.hp);
        assert(variants.length > 0); assert(variantNodes <= 256);
        for (const variant of variants) {
            assert.notEqual(JSON.parse(variant.position.state_json).sides[1].pokemon[0].hp, hypothesis.hp);
            assert.deepEqual(replayStep(opening, variant.step).observations.p1, hypothesis.next.observations.p1);
        }
        const secondChoices = {p1: 'move 4 1, move 2', p2: 'move 3, move 3'};
        const expected = advancePosition(actual.next.position, secondChoices, {mode: 'sample', seed: SEED}).observations.p1;
        const incorrect = advancePosition(hypothesis.next.position, secondChoices, {mode: 'sample', seed: SEED}).observations.p1;
        assert.notDeepEqual(expected, incorrect);
        const path = {opening, steps: [{seed: hypothesis.seed, choices: firstChoices}]};
        const history = {observations: [before, actual.next.observations.p1, expected],
            own_choices: [firstChoices.p1, secondChoices.p1]};
        const original = structuredClone({path, history});
        let nodes = 0;
        const result = await repairConditionedHistory(path, history, SEED,
            {available: () => nodes < 4096, consume: () => ++nodes});
        assert(result.supported, JSON.stringify({nodes, reason: result.reason, backtracks: result.backtracks}));
        assert.deepEqual({path, history}, original);
        let position = opening;
        for (const [index, step] of result.witnesses[0].steps.entries()) {
            const next = replayStep(position, step);
            assert.deepEqual(next.observations.p1, history.observations[index + 1]); position = next.position;
        }
    } finally { battle.destroy(); }
});
