'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const {createHybridFixture} = require('./fixtures/hybrid_cycle');
const {capturePosition, advancePosition} = require('./position_simulator');
const {replayConditioned, replayStep, conditionTransition} = require('./planner_chance');
const {projectionLoss} = require('./planner_chance');

const SEED = [380, 1, 2, 3], CHOICES = {p1: 'move 1 1, move 1 1', p2: 'move 3, move 3'};

test('an empty chance tape reproduces native seeded mechanics and cannot mutate its parent', () => {
    const battle = createHybridFixture();
    try {
        const position = capturePosition(battle, 'fixture'), original = position.state_json;
        const natural = advancePosition(position, CHOICES, {mode: 'sample', seed: SEED});
        const result = replayConditioned(position, CHOICES, SEED);
        assert.deepEqual(result.observations, natural.observations);
        assert.equal(position.state_json, original); assert(result.draws.some(draw => draw.kind === 'damage'));
        assert.throws(() => replayConditioned(position, CHOICES, SEED, [{index: 0, from: 0, to: 16, value: 16}]), /legal integer/);
        assert.throws(() => replayConditioned(position, CHOICES, SEED, [{index: 0, from: 0, to: 999, value: 0}]), /domain/);
        assert.throws(() => replayStep(position, {choices: CHOICES, seed: SEED, tape: []}), /explicit model/);
    } finally { battle.destroy(); }
});

test('conditioned legal events recover a known observation and independently reproduce every private field', () => {
    const battle = createHybridFixture();
    try {
        const position = capturePosition(battle, 'fixture');
        const expected = advancePosition(position, CHOICES, {mode: 'sample', seed: [380, 8, 9, 10]}).observations.p1;
        let nodes = 0;
        const result = conditionTransition(position, CHOICES, SEED, expected,
            {available: () => nodes < 256, consume: () => ++nodes});
        assert(result.supported, JSON.stringify(result)); assert(nodes <= 256);
        assert.equal(result.native_seed_witness, false); assert.equal(result.calibrated, false);
        const verified = replayStep(position, result.step);
        assert.deepEqual(verified.observations.p1, expected);
        assert.deepEqual(verified.position, result.position);
    } finally { battle.destroy(); }
});

test('conditioning cannot manufacture impossible private stats and refuses exhausted or forged tapes', () => {
    const battle = createHybridFixture();
    try {
        const position = capturePosition(battle, 'fixture');
        const expected = advancePosition(position, CHOICES, {mode: 'sample', seed: SEED}).observations.p1;
        expected.request.side.pokemon[0].condition = '999/999';
        let nodes = 0;
        const result = conditionTransition(position, CHOICES, SEED, expected,
            {available: () => nodes < 32, consume: () => ++nodes});
        assert.equal(result.supported, false); assert(nodes <= 32);
        const exhausted = conditionTransition(position, CHOICES, SEED, expected,
            {available: () => false, consume() { throw new Error('budget consumed'); }});
        assert.equal(exhausted.supported, false);
        assert.throws(() => replayConditioned(position, CHOICES, SEED,
            [{index: 511, from: 0, to: 16, value: 0}]), /unused draw/);
    } finally { battle.destroy(); }
});

test('accuracy conditioning can explain a native miss that annotates an earlier move line', () => {
    const battle = createHybridFixture();
    try {
        const position = capturePosition(battle, 'fixture');
        const choices = {p1: 'move 2 1, move 2', p2: 'move 3, move 3'};
        let expected;
        for (let index = 1; index < 64; ++index) {
            const next = advancePosition(position, choices, {mode: 'sample', seed: [390, index, 7, 8]}).observations.p1;
            if (next.log.some(line => line.startsWith('|-miss|'))) { expected = next; break; }
        }
        assert(expected);
        let nodes = 0;
        const conditioned = conditionTransition(position, choices, SEED, expected,
            {available: () => nodes < 256, consume: () => ++nodes});
        assert(conditioned.supported, conditioned.reason);
        assert.deepEqual(replayStep(position, conditioned.step).observations.p1, expected);
    } finally { battle.destroy(); }
});

test('a correct move with an unresolved display target outranks an unrelated secondary effect', () => {
    const expected = {log: ['|move|p1a: Blastoise|Surf|p2a: Snorlax|[spread] p1a,p2a,p2b']};
    const wrongEffect = {log: ['|-status|p1b: Blastoise|par']};
    const wrongTarget = {log: ['|move|p1a: Blastoise|Surf|p2b: Bronzong|[spread] p1a,p2a,p2b']};
    assert(projectionLoss(wrongTarget, expected) < projectionLoss(wrongEffect, expected));
});

test('removing one secondary mismatch improves alignment even when another remains at the same offset', () => {
    const expected = {log: ['|move|p1b: Blastoise|Water Gun|p2a: Snorlax', '|-damage|p2a: Snorlax|93/100']};
    const extra = {log: ['|-status|p2b: Bronzong|par', '|cant|p1b: Blastoise|par']};
    const fewer = {log: ['|cant|p1b: Blastoise|par']};
    assert(projectionLoss(fewer, expected) < projectionLoss(extra, expected));
});

test('conditioning escapes consecutive static and paralysis mismatches without changing private observations', () => {
    const battle = createHybridFixture({seed: [52576, 7824, 48209, 44704]});
    try {
        const position = capturePosition(battle, 'fixture');
        const choices = {p1: 'move 1 -2 terastallize, move 1 1', p2: 'move 4, move 1 1 terastallize'};
        const expected = advancePosition(position, choices,
            {mode: 'sample', seed: [11618, 39048, 13199, 45528]}).observations.p1;
        let nodes = 0;
        const result = conditionTransition(position, choices, [58866, 54388, 27113, 17548], expected,
            {available: () => nodes < 512, consume: () => ++nodes});
        assert(result.supported, result.reason);
        assert.deepEqual(replayStep(position, result.step).observations.p1, expected);
    } finally { battle.destroy(); }
});

test('repeated protect failure can revise both the target and annotations of its move line', () => {
    const battle = createHybridFixture();
    try {
        const choices = {p1: 'move 4, move 2', p2: 'move 3, move 3'};
        const first = advancePosition(capturePosition(battle, 'fixture'), choices, {mode: 'sample', seed: SEED});
        let expected;
        for (let index = 1; index < 32; ++index) {
            const result = advancePosition(first.position, choices, {mode: 'sample', seed: [393, index, 3, 4]});
            if (result.observations.p1.log.some(line => line === '|move|p1a: Pikachu|Protect||[still]')) {
                expected = result.observations.p1; break;
            }
        }
        assert(expected);
        let nodes = 0;
        const result = conditionTransition(first.position, choices, SEED, expected,
            {available: () => nodes < 512, consume: () => ++nodes});
        assert(result.supported, result.reason);
        assert.deepEqual(replayStep(first.position, result.step).observations.p1, expected);
    } finally { battle.destroy(); }
});

test('spread conditioning preserves later critical draws that precede the first damage display', () => {
    const battle = createHybridFixture({seed: [33978, 43720, 37057, 30494]});
    try {
        const position = capturePosition(battle, 'fixture');
        const choices = {p1: 'move 1 -2, move 3 terastallize', p2: 'move 1 2 terastallize, move 4'};
        const expected = advancePosition(position, {...choices, p2: 'move 1 1 terastallize, move 4'},
            {mode: 'sample', seed: [11033, 41007, 56411, 48497]}).observations.p1;
        assert(expected.log.includes('|-crit|p1a: Pikachu'));
        let nodes = 0;
        const result = conditionTransition(position, choices, [40618, 45523, 14544, 22269], expected,
            {available: () => nodes < 2048, consume: () => ++nodes});
        assert(result.supported, result.reason);
        assert.deepEqual(replayStep(position, result.step).observations.p1, expected);
    } finally { battle.destroy(); }
});
