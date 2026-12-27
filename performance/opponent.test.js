'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const { assignment } = require('./opponent_games');
const { semantic, flags, profile, weights, distribution, draw } = require('./opponent_policy');
const { examples, gradient, fit, compare } = require('./opponent_fit');
const { forecasts } = require('./review_match');
const { schedule } = require('./decision_suite');
const { panel } = require('./opponent_review');
const { regression } = require('./opponent_result');

test('random regression requires a decline beyond sampling uncertainty', () => {
    const incumbent = { value: 0.93, approximate95: [0.89, 0.97] };
    assert.equal(regression({ value: 0.9, approximate95: [0.86, 0.94] }, incumbent).regressed, false);
    assert.equal(regression({ value: 0.8, approximate95: [0.74, 0.86] }, incumbent).regressed, true);
});

test('search candidates share screens and separate confirmation teams', () => {
    const draws = (stage) => forecasts.map((trial) => schedule(stage, 'champion', trial.attempt, trial.base));
    const screens = draws('screen');
    assert.deepEqual(screens[0], screens[1]);
    assert.deepEqual(screens[0], screens[2]);
    const seen = new Set(screens[0].map((draw) => draw.seed));
    for (const group of draws('confirm')) {
        for (const seed of new Set(group.map((draw) => draw.seed))) {
            assert.ok(!seen.has(seed));
            seen.add(seed);
        }
    }
});

test('search reuses identical opponent choices across alternatives', () => {
    const view = { side: 'p1', log: [] };
    const settings = {
        replyMode: 'learned',
        opponent: { model: { strength: 0, weights: Array(20).fill(0), temperature: 1, mix: 1 } },
    };
    const record = {};
    const response = panel(view, [{ weight: 1 }], settings, record).response(0, 27);
    const request = { active: [{ moves: [{ id: 'surf' }] }], side: { pokemon: [{ ident: 'p2: A' }] } };
    const message = { command: 'move 1', logp: 0, options: [{ command: 'move 1', logp: 0 }] };
    assert.equal(response({ turn: 1 }, request, message, {}), -1);
    assert.equal(response({ turn: 1 }, request, message, {}), -1);
    assert.equal(record.forecasts, 1);
    assert.throws(() => response({}, request, { command: 'move 2' }, {}), /different sampled reply/);
});

test('game splits have unique seeds and balanced opponents', () => {
    const draws = Array.from({ length: 600 }, (_, gameIndex) => assignment(gameIndex));
    assert.equal(new Set(draws.map((draw) => draw.seed)).size, 600);
    for (const [split, group] of Object.entries(Object.groupBy(draws, (draw) => draw.split))) {
        assert.equal(group.length, split === 'train' ? 360 : 120);
        const cells = Object.values(Object.groupBy(group, (draw) => [draw.lane, draw.mode, draw.side].join('/')));
        assert.equal(cells.length, 24);
        assert.ok(cells.every((cell) => cell.length === group.length / 24));
    }
});

test('semantic labels preserve targets tera switches and vacant slots', () => {
    const request = {
        active: [{ moves: [{ id: 'protect' }] }, { moves: [{ id: 'helpinghand' }] }],
        side: { pokemon: [{ condition: '5/5' }, { condition: '4/4' }, { details: 'Pikachu, L80' }] },
    };
    assert.equal(semantic(request, '/choose switch 3, move 1 -1'), 'switch pikachu,helpinghand -1 0');
    const actionFlags = flags(semantic(request, 'move 1 terastallize, move 1 -1'));
    assert.ok(actionFlags.protect && actionFlags.tera && !actionFlags.focus);
    request.side.pokemon[0].condition = '0 fnt';
    assert.equal(semantic(request, 'move 1 -1'), 'pass,helpinghand -1 0');
});

test('observed ordering excludes allied actions and unsafe speed modifiers', () => {
    const view = {
        side: 'p1',
        log: ['|turn|1', '|move|p2a: A|Tackle', '|move|p2b: B|Surf', '|move|p1b: C|Protect'],
    };
    assert.deepEqual(profile(view).order, [['p2: A', 'p2: B']]);
    view.log.push('|-boost|p2a: A|spe|1');
    assert.deepEqual(profile(view).order, []);
    assert.equal(profile(view).guard, 0);
});

test('weight collapse leaves the original posterior intact', () => {
    const worlds = Array.from({ length: 8 }, () => ({ weight: 1 / 8 }));
    const factors = worlds.map((_, worldIndex) => ({ speed: 0, compatibility: worldIndex ? -2 : 2 }));
    assert.deepEqual(
        weights(worlds, factors, 1),
        worlds.map((world) => world.weight)
    );
    assert.ok(weights(worlds, factors, 0.1)[0] > 1 / 8);
});

test('joint likelihood gradient and masked sampling', () => {
    const actions = [
        { x: [1], command: 'protect 0 0,pass', i: 4, base: false },
        { x: [0], command: 'surf 0 0,pass', i: -1, base: true },
    ];
    const panel = {
        worlds: [{ weight: 1, actions }],
        factors: [{ speed: 0, compatibility: 0 }],
        actual: actions[0].command,
        hidden: {},
        game: 0,
    };
    const example = examples(panel)[0],
        lossGradient = [0];
    const loss = (weight, gradientBuffer = [0]) =>
        gradient({ temperature: 1, weights: [weight] }, example, gradientBuffer);
    loss(0.2, lossGradient);
    assert.ok(Math.abs(lossGradient[0] - (loss(0.20001) - loss(0.19999)) / 0.00002) < 1e-8);
    const model = { ...fit([panel]), mix: 1, strength: 0 };
    const probabilities = distribution(actions, model);
    assert.ok(probabilities[0] > 0.9);
    assert.equal(draw(actions, probabilities, 0.5), 4);
    assert.equal(draw(actions, probabilities, 0.999999), -1);
    assert.ok(compare([panel], model).passed);
});
