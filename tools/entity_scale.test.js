'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const {pool, matchup} = require('./entity_teams');
const {actions, checkCursor, summarize} = require('./entity_scale');

test('every roster is legal and each split has its own species', () => {
    const teams = pool();
    assert.equal(teams.length, 32);
    assert.equal(new Set(teams.map(team => team.map(x => x.species).sort().join())).size, 32);
    const seen = new Set();
    for (const group of [teams.slice(0,16), teams.slice(16,24), teams.slice(24)]) {
        const species = new Set();
        for (const team of group) {
            assert.equal(new Set(team.map(x => x.species)).size, 6);
            for (const member of team) {
                assert.ok(!seen.has(member.species));
                species.add(member.species);
            }
        }
        for (const name of species) seen.add(name);
    }
});

test('paired games cover all ordered matchups within each split', () => {
    for (const [split, start, size] of [['training',0,16], ['development',16,8], ['confirmation',24,8]]) {
        const seen = new Set();
        for (let i = 0; i < size * (size - 1); i++) {
            const pair = matchup(split, i * 2);
            assert.deepEqual(pair, matchup(split, i * 2 + 1));
            assert.ok(pair.every(n => n >= start && n < start + size));
            assert.notEqual(pair[0], pair[1]);
            seen.add(pair.join());
        }
        assert.equal(seen.size, size * (size - 1));
    }
});

test('continuation checks parent optimizer steps and truncated milestones', () => {
    const parent = {seed: 1, updates: 780};
    const state = {seed: 1, consumed: 5500, snapshots: [{decisions: 5000}, {decisions: 5500}],
        training: Array.from({length: 24}, (_, index) => ({game: {index, decisions: 21},
            update: {episode: 21, accepted: index === 23 ? 17 : 21, consumed: Math.min(5500, 5021 + 21 * index),
                updates: 782 + index * 2, kl: 0.01, updated_entropy: 2, updated_terminal_mse: 1}}))};
    checkCursor(state, parent);
    assert.throws(() => checkCursor(state, {...parent, updates: 0}));
    state.training.at(-1).update.accepted++;
    assert.throws(() => checkCursor(state, parent));
    state.training.at(-1).update.accepted--;
    state.snapshots.pop();
    assert.throws(() => checkCursor(state, parent));
});

test('only accepted actions inside the trained prefix contribute', () => {
    const trace = [{type: 'request', payload: {active: [{moves: [{id: 'icebeam'}]}]}},
        {type: 'decision_accepted', command: '/choose move 1 terastallize -2, switch 5'},
        {type: 'decision_accepted', command: '/choose move 1 1, switch 6'}];
    const row = actions(trace, 1);
    assert.deepEqual(row, {explicitly_targeted_damaging_moves: 1, damaging_partner_targets: 1, tera: 1, moves: 1, switches: 1});
    const report = summarize(['win','draw','loss'].map(result => ({result: {result}, actions: row})));
    assert.equal(report.win_rate, 1 / 3);
    assert.equal(report.draws, 1);
});
