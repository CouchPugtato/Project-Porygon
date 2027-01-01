'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { inputs, targets, distribution, roles } = require('./reply_model');
const { mixedChoice } = require('./response_search');

const actions = ['protect 0 0,switch pikachu', 'thunderbolt 2 1,earthpower 2 0'].map(command =>
    ({ command, x: Array(20).fill(0) }));

test('reply targets retain legal alternatives when an observed move is absent', () => {
    const exact = targets(actions, actions[1].command);
    const missing = targets(actions, 'protect 0 0,switch meowth');
    assert.ok(exact[1] > 0.8);
    assert.ok(missing[0] > missing[1]);
    assert.ok(Math.abs(missing[0] + missing[1] - 1) < 1e-10);
    assert.deepEqual(roles(actions[1].command), [0, 0, 1, 1, 0, 0, 1, 1]);
});

test('style ablation leaves observed moves and other inputs intact', () => {
    const action = { ...actions[0], x: Array(20).fill(1) };
    const masked = inputs(action, false);
    assert.deepEqual(masked.slice(13, 20), [1, 0, 0, 0, 0, 0, 1]);
    assert.equal(action.x[14], 1);
    const weights = Array(300).fill(0);
    weights[14] = 1;
    weights[24] = 1000;
    const model = { weights, temperature: 1 };
    assert.deepEqual(distribution([action, actions[1]], model, false), [0.5, 0.5]);
    assert.deepEqual(distribution([action, actions[1]], model), [1, 0]);
    assert.throws(() => distribution(actions, { weights, temperature: 0 }));
});

function games(first, second) {
    return [0.2, 0.3, 0.5].map(weight => [first, second].map(scores => ({ weight, scores })));
}

test('a single mixed action covers both simultaneous replies', () => {
    const groups = games([1, 0], [0, 1]);
    const equilibrium = mixedChoice(groups, 1, 14, 0);
    assert.equal(equilibrium.probability, 0.5);
    assert.equal(equilibrium.gain, 0.5);
    assert.deepEqual(mixedChoice(groups, 1, 14, 0), equilibrium);
    assert.equal(mixedChoice(groups, 0, 14, 0).change, false);
    assert.equal(mixedChoice(groups, 1, 14, 0.6).change, false);
});

test('dominant action and malformed response matrices', () => {
    const groups = games([0, 1], [0.1, 0.9]);
    for (const risk of [0, 0.35, 1]) assert.equal(mixedChoice(groups, risk, 5, 0.04).change, true);
    assert.throws(() => mixedChoice(groups, 2, 5, 0.04));
    groups[0].pop();
    assert.throws(() => mixedChoice(groups, 1, 5, 0.04));
});

test('native reply fit learns legal preferences and rejects truncated datasets', {
    skip: !process.env.PORYGON_REPLY_FIT
}, async context => {
    const { mkdtemp, writeFile, appendFile, rm } = require('node:fs/promises');
    const { tmpdir } = require('node:os');
    const { join } = require('node:path');
    const { execFileSync } = require('node:child_process');
    const directory = await mkdtemp(join(tmpdir(), 'reply-fit-'));
    context.after(() => rm(directory, { recursive: true, force: true }));
    const dataset = join(directory, 'examples.bin');
    const labels = targets(actions, actions[1].command);
    const examples = Array.from({ length: 51 }, (_, index) => [
        Number(index === 50), actions.length, 1,
        ...actions.flatMap((action, slot) => [...inputs(action), labels[slot]])
    ]);
    await writeFile(dataset, Buffer.from(Float64Array.from(examples.flat()).buffer));
    const fit = () => JSON.parse(execFileSync(process.env.PORYGON_REPLY_FIT, [dataset]));
    const model = fit();
    assert.ok(distribution(actions, { ...model, temperature: 1 })[1] > 0.9);
    assert.deepEqual(fit(), model);
    await appendFile(dataset, Buffer.of(1));
    assert.throws(fit, error => error.status === 2);
});
