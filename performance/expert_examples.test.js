'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const { promisify } = require('node:util');
const execute = promisify(require('node:child_process').execFile);
const { evaluator, calibration } = require('./expert_value');
const { load } = require('./champions');
const { assignment, collect } = require('./expert_positions');
const { teacherTarget, splitFor, encode, verifiedChange, weightedSample } = require('./expert_examples');

test('teacher targets depend on review margin and never use the test panels', () => {
    const position = { played: 'a', commands: ['a', 'b'] };
    const audit = { played: 'a', alternative: 'b', reviews: { 8: { difference: 0.1 } }, checks: [1, 1] };
    const target = teacherTarget(position, audit, 8);
    assert.ok(target.probability > 0.5 && target.weight > 0.25);
    assert.deepEqual(teacherTarget(position, { ...audit, checks: [-1, -1] }, 8), target);
    assert.throws(() => teacherTarget(position, audit, 32), /proposal/);
    audit.reviews[8].difference = 0.05;
    assert.equal(teacherTarget(position, audit, 8).probability, 0.5);
    audit.reviews[8].difference = -0.2;
    assert.ok(teacherTarget(position, audit, 8).probability < 0.01);
});

test('related teams always map to one split', () => {
    const rosters = Array.from({ length: 250 }, (_, index) => 'team' + index);
    assert.deepEqual(rosters.map(splitFor).reverse(), rosters.reverse().map(splitFor));
    assert.equal(new Set(rosters.map(splitFor)).size, 3);
});

test('native teacher objectives learn a synthetic preference and value without publishing to the league',
    { skip: process.env.PORYGON_EXPERT_TESTS !== '1' }, async context => {
        const directory = await fs.mkdtemp(path.join(os.tmpdir(), 'expert-fixture-'));
        context.after(() => fs.rm(directory, { recursive: true, force: true }));
        const champion = await load();
        const parent = champion.ctx.parents[0];
        const { position } = await collect(champion, assignment(9, 1580000000), async () => {});
        const native = await evaluator(parent, 2);
        try {
            const [single] = await native.predict([position.view]);
            const batch = await native.predict(Array(8).fill(position.view));
            assert.deepEqual(batch, Array(8).fill(single));
            await assert.rejects(native.predict([]), /invalid value batch/);
        } finally {
            await native.close();
        }
        const target = { alternative: position.commands[1], probability: 1, weight: 1 };
        const fixture = { position, outcome: 1, target, verification: { continuation: 1, gain: 1 } };
        const examples = Array.from({ length: 12 }, (_, index) => encode({ ...fixture, split: index % 3 }, index));
        const replay = path.join(directory, 'views');
        const labels = path.join(directory, 'labels');
        await fs.writeFile(replay, examples.map(sample => sample.replay).join(''));
        await fs.writeFile(labels, examples.map(sample => sample.label).join(''));
        for (const objective of ['policy', 'preference', 'value']) {
            const output = path.join(directory, objective + '.bin');
            const args = [parent.checkpoint, parent.contract, replay, labels, output, 'a'.repeat(64), objective, '611', '6'];
            const { stdout } = await execute('build-local/throughput/expert_fit.exe', args, { windowsHide: true });
            const rows = stdout.trim().split(/\r?\n/).map(line => JSON.parse(line));
            const before = rows.find(row => row.split === 'parent');
            const after = rows.find(row => row.split === 'holdout');
            const metric = { policy: 'nll', preference: 'preference_loss', value: 'brier' }[objective];
            assert.ok(after.epoch > 0 && after[metric] < before[metric], objective + ' did not learn');
            if (objective === 'value') {
                const sha256 = await require('../tools/tactical_teacher_smoke').hashFile(output);
                const student = await evaluator({ checkpoint: output, sha256, contract: 'a'.repeat(64) });
                try {
                    const [score] = await student.predict([position.view]);
                    assert.ok(Math.abs((score - 1) ** 2 - after.brier) < 1e-8);
                } finally {
                    await student.close();
                }
            }
            await assert.rejects(execute('build-local/throughput/expert_fit.exe', args, { windowsHide: true }), /already exists/);
        }
    });

test('calibration accounts for endpoint scores and separates rollout errors', () => {
    const metrics = calibration([{ predicted: 1, actual: 0, rollout: 1 }, { predicted: 0, actual: 0 }]);
    assert.equal(metrics.calibrationError, 0.5);
    assert.equal(metrics.brier, 0.5);
    assert.equal(metrics.continuationMse, 0);
    assert.equal(metrics.bins.length, 2);
});

test('only two positive checks boost a training change relative to ordinary samples', () => {
    const sample = { split: 0, target: { probability: 0.8, weight: 0.75 }, checks: [0.2, 0.1] };
    assert.equal(weightedSample(sample), sample);
    for (const checks of [[], [1], [1, 0], [0.1, -0.1], [1, Infinity]]) {
        const ordinary = { ...sample, checks };
        assert.equal(weightedSample(ordinary).target.weight, 0.25);
        assert.equal(ordinary.target.weight, 0.75);
        for (const split of [1, 2]) assert.deepEqual(weightedSample({ ...ordinary, split }), { ...ordinary, split });
    }
    assert.equal(verifiedChange({ ...sample, target: { probability: 0.1 } }), false);
});

test('export follows seed order and excludes duplicate views and audit rosters', () => {
    const { selectRows } = require('./expert_dataset');
    const battle = (seed, roster, turn) => ({ result: { draw: { seed }, invalid: [],
        rows: [{ roster, position: { view: { turn } } }] } });
    const completed = [battle(4, 'new', 2), battle(2, 'new', 1), battle(1, 'old', 3), battle(3, 'new', 1)];
    const selected = selectRows(completed, 2, new Set(['old']));
    assert.equal(selected.duplicates.length, 2);
    assert.deepEqual(selected.rows.map(row => row.position.view.turn), [1, 2]);
    assert.throws(() => selectRows(completed, 3, new Set(['old'])), /eligible/);
});

test('fit selection uses validation and rejects a holdout selected checkpoint', () => {
    const { summarize } = require('./expert_training');
    const parent = { split: 'parent', count: 40, epoch: 0, nll: 2, correct: 10, ranked: 20, regret: 0.1 };
    const validation = { ...parent, split: 'validation', nll: 1.8 };
    const holdout = { ...parent, split: 'holdout', nll: 1.7, epoch: 1, correct: 12, regret: 0.09 };
    const rows = [parent, validation, { ...validation, epoch: 1, nll: 1.4 }, holdout];
    const assess = () => summarize('policy', rows, [320, 40, 40]);
    assert.equal(assess().improved, true);
    holdout.regret = 0.11;
    assert.equal(assess().improved, false);
    holdout.epoch = 2;
    assert.throws(assess, /inconsistent/);
});

test('value comparison counts correlated decisions once per team', () => {
    const { compareValues } = require('./expert_value');
    const sample = { position: { phase: 'opening' }, roster: 'same', verification: { continuation: 1 }, outcome: 1 };
    const report = compareValues([sample, sample, { ...sample, roster: 'other' }], [1, 1, 0], [0, 0, 1]);
    assert.equal(report.brierGainByRoster.n, 2);
    assert.equal(report.brierGainByRoster.value, 0);
    assert.equal(report.all.count, 3);
});
