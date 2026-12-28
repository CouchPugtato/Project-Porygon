'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { draws, recorder, teams, scope } = require('./ceiling_positions');
const { unpack, disclose, committed } = require('./ceiling_state');
const { contrast } = require('./ceiling_report');
const { battleSeeds } = require('../tools/tactical_teacher_smoke');
const { FORMAT, restorePosition, pendingSides, playerObservation } = require('../tools/position_simulator');

test('prechoice fixtures contain neither pending selection and preserve both public views', () => {
    const turns = new Map();
    const Stream = recorder(turns);
    const stream = new Stream();
    const seeds = battleSeeds(1591000000, 0, true);
    stream._writeLine('start', JSON.stringify({ formatid: FORMAT, seed: seeds.battle }));
    try {
        teams(seeds).forEach((team, index) => {
            const side = 'p' + (index + 1);
            stream._writeLine('player', side + ' ' + JSON.stringify({ name: side, team }));
        });
        const view = playerObservation(stream.battle, 'p1');
        stream._writeLine('p2', 'default');
        const { snapshot } = turns.get(view.turn);
        const restored = restorePosition(snapshot, { mode: 'sample', seed: [4, 3, 2, 1] });
        try {
            assert.deepEqual(pendingSides(restored), ['p1', 'p2']);
            assert.deepEqual(playerObservation(restored, 'p1'), view);
            const sample = { scope, trainingEligible: false, snapshot, view };
            assert.equal(unpack(sample).size, 6);
            assert.throws(() => unpack({ ...sample, trainingEligible: true }));
            assert.throws(() => unpack({ ...sample, scope: 'live' }));
            assert.throws(() => unpack({ ...sample, view: { ...view, turn: 99 } }));
        } finally { restored.destroy(); }
    } finally { stream.battle.destroy(); }
});

test('selective disclosure keeps all other fields and the source sample unchanged', () => {
    const guessed = { moves: ['protect'], item: 'leftovers', ability: 'static', nature: 'hardy', teraType: 'Fire' };
    const actual = { moves: ['thunder'], item: 'lifeorb', ability: 'plus', nature: 'bold', teraType: 'Water' };
    const sets = [{ key: 'p2: Known', set: guessed }, { key: 'p2: Reserve 1', set: guessed }];
    const truth = new Map([['p2: Known', { set: actual }], ['p2: New', { set: actual }]]);
    const original = structuredClone(sets);
    for (const [mode, fields] of Object.entries({ public: [], moves: ['moves'], equipment: ['ability', 'item'], stats: ['nature'] })) {
        const [known, reserve] = disclose(sets, truth, mode);
        for (const name of Object.keys(guessed))
            assert.deepEqual(known.set[name], fields.includes(name) ? actual[name] : guessed[name]);
        assert.deepEqual(reserve.set, guessed);
    }
    const [known, reserve] = disclose(sets, truth, 'bench');
    assert.deepEqual(known.set, guessed);
    assert.deepEqual(reserve.set, actual);
    assert.deepEqual(original, sets);
    assert.throws(() => disclose(sets, truth, 'full'));
});

test('an unavailable committed action cannot silently become another response', () => {
    const response = committed('move 2 1, move 1 1');
    const message = { command: '/choose move 1 1, move 1 1', options: [] };
    assert.throws(() => response(null, null, message), /unavailable/);
    message.options.push({ command: '/choose move 2 1, move 1 1' });
    assert.equal(response(null, null, message), 0);
});

test('diagnostics pair by decision and retain unchanged decisions as zero gains', () => {
    const same = { choices: { exact: 0, public: 0 }, values: { 0: null } };
    const change = { choices: { exact: 1, public: 0 }, values: [0.25, 0.75] };
    const report = contrast([same, change, { ...change, invalid: 'missing' }, { choices: {} }], 'exact', 'public');
    assert.equal(report.gain.n, 2);
    assert.equal(report.gain.value, 0.25);
    assert.equal(report.changed.value, 0.5);
    assert.throws(() => contrast([{ ...change, values: {} }], 'exact', 'public'));
});

test('private decision schedules use unique games and disjoint partitions', () => {
    assert.equal(new Set(draws.map(draw => draw.seed)).size, 2000);
    assert.deepEqual(Object.values(Object.groupBy(draws, draw => draw.split)).map(rows => rows.length), [1200, 400, 400]);
    assert.equal(new Set(draws.map(draw => draw.phase + draw.opponent + draw.seat)).size, 24);
});
