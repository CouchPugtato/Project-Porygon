'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { simulatedView, sharedResponse, strategy, variants, attach } = require('./response_search');
const { assignment } = require('./response_trial');
const { semantic } = require('./opponent_policy');

test('the opponent response cannot change after seeing an alternative command', () => {
    let calls = 0;
    const predict = sharedResponse(() => calls++);
    const message = { options: [{ command: 'move 2 1, pass' }, { command: 'move 1 1, pass' }] };
    assert.equal(predict(null, null, message), 0);
    assert.equal(predict(null, null, message), 0);
    assert.equal(calls, 1);
    assert.throws(() => predict(null, null, { options: message.options.slice().reverse() }), /inconsistent/);
});

test('private snapshots never enter public rollouts even on unchanged branches', async () => {
    const fixture = { position: { origin: 'fixture' } };
    assert.throws(() => simulatedView(fixture, 'p1'), /sampled/);
    for (const variant of variants) {
        const runner = { matched: () => assert.fail('private runner executed'), response: 'defense' };
        attach({ runners: [runner] }, variant, {});
        await assert.rejects(runner.matched(fixture, {}, 1), /forbidden/);
    }
});

test('the reply blend preserves defensive replies and diversifies the other two lanes', () => {
    assert.equal(strategy('blend', 'defense'), 'original');
    assert.equal(strategy('blend', () => 0), 'original');
    assert.equal(strategy('blend', 'attack'), 'mirror');
    assert.equal(strategy('blend', 'raw'), 'consensus');
    assert.throws(() => strategy('private', 'raw'));
});

test('semantic action comparison survives reordered moves but distinguishes targets', () => {
    const first = { active: [{ moves: [{ id: 'protect' }, { id: 'tackle' }] }, {}] };
    const second = { active: [{ moves: first.active[0].moves.slice().reverse() }, {}] };
    const expected = semantic(first, 'move 2 1, pass');
    assert.equal(semantic(second, 'move 1 1, pass'), expected);
    assert.notEqual(semantic(second, 'move 1 2, pass'), expected);
    assert.notEqual(semantic(second, 'move 2 1, pass'), expected);
});

test('public responses use matched screening teams and independent confirmation teams', () => {
    const screens = variants.map(variant => assignment({}, variant, 'screen', 'champion'));
    const confirmations = variants.map(variant => assignment({}, variant, 'confirm', 'champion'));
    assert.deepEqual(screens[0].draws, screens[1].draws);
    assert.deepEqual(screens[0].draws, screens[2].draws);
    assert.equal(new Set(confirmations.map(group => group.draws[0].seed)).size, variants.length);
    for (const { draws } of confirmations) {
        assert.equal(draws.length, 2400);
        assert.equal(draws.filter(draw => draw.reverse).length, 1200);
    }
});

test('trapping disclosures select a fresh response shared by every retried branch', () => {
    let calls = 0;
    const predict = sharedResponse(() => { calls++; return 0; });
    const initial = { active: [{ maybeTrapped: true }] };
    const updated = { active: [{ trapped: true }] };
    for (let branch = 0; branch < 3; branch++) {
        assert.equal(predict(null, initial, { options: [{ command: 'switch 3, pass' }] }), 0);
        assert.equal(predict(null, updated, { options: [{ command: 'move 1 1, pass' }] }), 0);
    }
    assert.equal(calls, 2);
});
