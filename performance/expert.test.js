'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { gap, proposals, summarize } = require('./expert');

function example(first, second, changed = true) {
    return { phase: 'middle', reviews: { 8: { changed, elapsedMs: 12, branches: 48 } },
        checks: changed ? [first, second] : [] };
}

test('proposal limit protects incumbent and removes equivalent tera spellings', () => {
    const incumbent = '/choose move 2 terastallize 1, move 3';
    const choices = proposals(incumbent, ['move 2 1 terastallize, move 3', incumbent, 'switch 4, move 3']);
    assert.deepEqual(choices, [incumbent, 'switch 4, move 3']);
    assert.equal(proposals(incumbent, Array.from({ length: 20 }, (_, index) => String(index))).length, 8);
});

test('paired comparisons normalize belief weights and keep draws', () => {
    assert.equal(gap([{ weight: 3, scores: [0, 1] }, { weight: 1, scores: [1, 0.5] }]), 0.625);
    assert.throws(() => gap([]), /invalid comparison/);
});

test('unchanged decisions count toward overall gain and invalid positions reduce coverage', () => {
    const rows = [example(0.5, 0.5), example(0, 0, false), { invalid: 'weak evidence' }];
    const result = summarize(rows, 8);
    assert.equal(result.coverage, 2 / 3);
    assert.equal(result.benefit.value, 0.5);
    assert.equal(result.overall.value, 0.25);
    assert.equal(result.phases.middle.changed, 1);
    assert.equal(result.passed, false);
});

test('teacher requires independent positive panels and enough changed positions', () => {
    const positions = Array.from({ length: 120 }, () => example(0.25, 0.125));
    assert.equal(summarize(positions, 8).passed, true);
    assert.equal(summarize(positions.slice(1), 8).passed, false);
    assert.equal(summarize(positions.map(() => example(0.5, -0.125)), 8).passed, false);
    assert.equal(summarize(positions.concat(Array(41).fill({ invalid: 'weak evidence' })), 8).passed, false);
    assert.equal(summarize(positions.map((row, index) => index % 2 ? example(-0.49, -0.49) :
        example(0.5, 0.5)), 8).passed, false);
    assert.throws(() => summarize(positions, 16), /incomplete budget/);
    assert.throws(() => summarize([{ ...positions[0], checks: [0.5] }], 8), /terminal evidence/);
});

test('fresh collection rotates phases lanes opponents and sides with unique battle seeds', () => {
    const { assignment } = require('./expert_positions');
    const draws = Array.from({ length: 72 }, (_, index) => assignment(index, 1605000000));
    assert.equal(new Set(draws.map(draw => draw.seed)).size, 72);
    assert.equal(new Set(draws.map(draw => [draw.phase, draw.side, draw.lane, draw.opponent].join('/'))).size, 72);
});
