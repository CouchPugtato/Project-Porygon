'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { trainingExamples, evaluateLeaf } = require('./leaf_training');
const { fitSamples } = require('./strategic_fit');

function leaf(pressure, outcomes) {
    return { baseline: [pressure], extra: [0], score: 0.5, embedding: Array(128).fill(0), outcomes };
}

const leading = leaf(1, [1, 1, 1, 0]);
const losing = leaf(-1, [0, 0, 1, 0]);
const groups = [{ weight: 0.25, rows: [leading, losing, { terminal: 1 }] }];

test('continuations average outcomes and pairwise labels exclude tied continuations', () => {
    const labels = objective => trainingExamples(groups, objective).map(({ target, weight }) => [target, weight]);
    assert.deepEqual(labels('outcome'), [[1, 0.25], [0, 0.25]]);
    assert.deepEqual(labels('continuation'), [[0.75, 0.25], [0.25, 0.25]]);
    assert.deepEqual(labels('pairwise'), [[0, 0.125], [1, 0.125]]);
    assert.equal(trainingExamples([{ rows: [leading, leading], weight: 1 }], 'pairwise').length, 0);
    assert.throws(() => trainingExamples([{ rows: [leading, leaf(1, [1])] }], 'pairwise'));
});

test('native comparisons are symmetric and require complete pairs', {
    skip: !process.env.PORYGON_VALUE_FIT
}, () => {
    const config = { paired: true, threads: 1, trainer: process.env.PORYGON_VALUE_FIT };
    const samples = trainingExamples(groups, 'pairwise');
    const models = fitSamples(samples, config);
    assert.deepEqual(models, fitSamples([...samples].reverse(), config));
    for (const model of models) {
        assert.ok(evaluateLeaf(model, leading) > evaluateLeaf(model, losing));
        assert.equal(evaluateLeaf(model, leading, 0), 0.5);
        assert.equal(model.coefficients.at(-1), 0);
    }
    assert.throws(() => fitSamples(samples.slice(0, 1), config));
    assert.throws(() => fitSamples([samples[0], samples[0]], config));
});
