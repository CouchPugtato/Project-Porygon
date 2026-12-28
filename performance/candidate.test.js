'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { draws } = require('./candidate_positions');
const { allocate } = require('./candidate_search');
const { score, fit, shortlist } = require('./candidate_ranker');
const { diagnosis } = require('./candidate_fit');
const { assignment, variants } = require('./candidate_trial');

test('fresh candidate positions keep every game in one split', () => {
    assert.equal(new Set(draws.map(draw => draw.seed)).size, 1000);
    const splits = Object.groupBy(draws, draw => draw.split);
    assert.deepEqual(Object.values(splits).map(group => group.length), [600, 200, 200]);
    for (const group of Object.values(splits)) {
        assert.equal(new Set(group.map(draw => draw.side)).size, 2);
        assert.equal(new Set(group.map(draw => draw.lane)).size, 3);
        assert.equal(new Set(group.map(draw => draw.phase)).size, 3);
    }
});

test('pairwise fit learns relative preferences regardless of order or score offset', () => {
    const worse = { inputs: [1, 0], value: 0.1 };
    const better = { inputs: [0, 1], value: 0.9 };
    const model = fit([[worse, better], [better, worse]], 0.05);
    assert.ok(score(model.weights, better.inputs) > score(model.weights, worse.inputs));
    assert.deepEqual(fit([[better, worse], [worse, better]], 0.05), model);
    assert.deepEqual(fit([[{ ...better, value: 2.9 }, { ...worse, value: 2.1 }]], 0.05).weights, model.weights);
    assert.throws(() => fit([[worse, worse]], 0.05), /no distinguishable/);
    assert.throws(() => score([1], []), /dimensions/);
});

test('small pools preserve the original command and avoid duplicate actions', () => {
    const played = '/choose move 1 1, move 1 1';
    const alternative = '/choose move 2 1, move 1 1';
    const pool = { pool: [], commands: [played.slice(8), alternative], native: [played] };
    assert.deepEqual(shortlist({}, {}, pool, played, [], 5), [played, alternative]);
});

test('uncertainty reallocates width without consuming the late reserve', () => {
    const budget = allocate(true);
    const proposals = { pool: [{ score: 0.7 }, { score: 0.2 }] };
    assert.equal(budget.width(3, false, {}, proposals), 0);
    assert.equal(budget.width(4, false, {}, proposals), 3);
    assert.equal(budget.width(4, false, { estimate: { error: 0.08 } }, proposals), 6);
    budget.spend(false, 3);
    budget.spend(false, 3);
    budget.spend(false, 6);
    assert.equal(budget.available(7, false), false);
    assert.equal(budget.width(8, true, { agreement: false }, proposals), 5);
    budget.spend(true, 5);
    assert.equal(budget.available(9, true), false);
});

test('fixed allocation keeps the two middle and one late champion reviews', () => {
    const budget = allocate(false);
    for (const turn of [4, 5]) {
        assert.equal(budget.width(turn, false), 6);
        budget.spend(false, 6);
    }
    assert.equal(budget.available(6, false), false);
    assert.equal(budget.width(7, true), 5);
    budget.spend(true, 5);
    assert.equal(budget.available(8, true), false);
});

test('missed alternatives separate search coverage from shortlist coverage', () => {
    const ranking = { gap: 0.1, alternative: '/choose move 1 1, pass', gains: [0.3, -0.2] };
    const rows = [{ ranking, position: { searched: [], shortlist: [ranking.alternative] } },
        { ranking, position: { searched: ['move 1 1, pass'], shortlist: [] } }];
    const summary = diagnosis(rows);
    assert.equal(summary.missed.count, 1);
    assert.equal(summary.unlisted.count, 0);
    assert.equal(summary.flagged.repeated, 0);
});

test('challengers share development games and have separate balanced confirmation games', () => {
    const screens = variants.map(variant => assignment({}, variant, 'screen', 'champion'));
    assert.deepEqual(screens[0].draws, screens[2].draws);
    assert.equal(new Set(screens.map(screen => screen.id)).size, 3);
    const confirmations = variants.map(variant => assignment({}, variant, 'confirm', 'champion'));
    assert.equal(new Set(confirmations.map(trial => trial.draws[0].seed)).size, 3);
    for (const trial of confirmations) {
        assert.equal(trial.draws.length, 2400);
        assert.equal(trial.draws.filter(draw => draw.reverse).length, 1200);
    }
});
