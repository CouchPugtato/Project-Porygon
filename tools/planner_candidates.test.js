'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const {CandidatePool, parameterDistance} = require('./planner_candidates');

const sets = attack => [{key: 'p2: Snorlax', set: {species: 'Snorlax', nature: 'Hardy',
    moves: ['tackle', 'protect'], ivs: {atk: attack}, evs: {hp: 1}}}];
const candidate = (attack, prefix, loss, tag = 1) => ({sets: sets(attack), seed: [1, 2, 3, 4],
    matched_boundaries: prefix, loss,
    steps: Array.from({length: prefix + 1}, (_, index) => ({seed: [tag, index, 3, 4],
        choices: {p1: 'move 1 1', p2: 'move 1 1'}}))});

test('paired candidates retain distinct latent histories for one build without failed continuations', () => {
    const pool = new CandidatePool(), first = candidate(31, 2, 10), second = candidate(31, 2, 9, 2);
    const original = structuredClone({first, second});
    pool.retain(first); pool.retain(second);
    assert.equal(pool.entries.length, 2);
    assert.equal(pool.entries[0].build_key, pool.entries[1].build_key);
    assert.notEqual(pool.entries[0].history_key, pool.entries[1].history_key);
    assert(pool.entries.every(entry => entry.steps.length === 2));
    assert.deepEqual({first, second}, original);
    const chosen = pool.choose(sets(31)); chosen.steps[0].choices.p2 = 'corrupted';
    assert(pool.entries.every(entry => entry.steps[0].choices.p2 === 'move 1 1'));
    assert.equal(pool.retain(candidate(31, 2, 20)), false);
});

test('retention protects strong prefixes while keeping diverse builds inside fixed memory and entry limits', () => {
    const pool = new CandidatePool();
    pool.retain(candidate(31, 4, 5)); pool.retain(candidate(31, 4, 6, 2));
    for (const attack of [0, 8, 16, 24, 30]) pool.retain(candidate(attack, 1, attack + 10));
    assert.equal(pool.entries.length, 4);
    assert.equal(pool.entries.filter(entry => entry.matched_boundaries === 4).length, 2);
    assert(new Set(pool.entries.map(entry => entry.build_key)).size > 1);
    assert(pool.bytes <= 512 * 1024);
    const oversized = candidate(31, 1, 0);
    oversized.steps[0].padding = 'x'.repeat(512 * 1024);
    const before = structuredClone(pool.entries);
    assert.equal(pool.retain(oversized), false); assert.deepEqual(pool.entries, before);
    assert.throws(() => pool.retain({...candidate(31, 2, 1), matched_boundaries: 128}), /bounded matching prefix/);
    assert.throws(() => pool.retain(candidate(31, 2, Infinity)), /finite loss/);
});

test('nearby builds reuse their explanations and equal build alternatives receive search turns', () => {
    const pool = new CandidatePool();
    assert.equal(pool.choose(sets(31)), null);
    pool.retain(candidate(0, 3, 1)); pool.retain(candidate(31, 2, 2)); pool.retain(candidate(31, 2, 3, 2));
    const first = pool.choose(sets(30)), second = pool.choose(sets(30));
    assert.equal(first.sets[0].set.ivs.atk, 31); assert.equal(second.sets[0].set.ivs.atk, 31);
    assert.notEqual(first.history_key, second.history_key);
    assert.equal(parameterDistance(sets(31), sets(31)), 0);
    assert(parameterDistance(sets(30), sets(31)) < parameterDistance(sets(0), sets(31)));
});
