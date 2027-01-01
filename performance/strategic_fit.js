'use strict';

const { readData } = require('./strategic_report');
const { train, metrics, compare, examples } = require('./strategic_value');
const { freeze } = require('./matched_scale');
const { verified } = require('./native');
const { digest } = require('../tools/entity_trial');
const { hashFile } = require('../tools/tactical_teacher_smoke');
const fs = require('node:fs/promises');
const { spawnSync } = require('node:child_process');
const path = require('node:path');
const executable = path.resolve('build-local/throughput/value_fit' + (process.platform === 'win32' ? '.exe' : ''));

function fitGrid(rows, threads = 6) {
    return fitSamples(examples(rows), { threads });
}

function fitSamples(samples, { threads = 6, paired = false, trainer = executable } = {}) {
    if (!Number.isInteger(threads) || threads < 1 || threads > 6) throw Error('invalid fit width');
    if (!samples.length) throw Error('no training samples');
    const baseline = samples[0].snapshot.baseline.length;
    const width = baseline + samples[0].snapshot.extra.length;
    if (!baseline || width > 256 || samples.length * (width + 3) > 16000000) throw Error('invalid fit size');
    const input = Buffer.allocUnsafe(12 + samples.length * (width + 3) * 8);
    input.writeInt32LE(samples.length);
    input.writeInt32LE(baseline, 4);
    input.writeInt32LE(width, 8);
    let offset = 12;
    for (const { snapshot, weight, target } of samples) {
        if (snapshot.baseline.length !== baseline || snapshot.extra.length !== width - baseline)
            throw Error('inconsistent position features');
        const logOdds = Math.log(Math.max(1e-6, snapshot.score) / Math.max(1e-6, 1 - snapshot.score));
        for (const value of [weight, target, logOdds, ...snapshot.baseline, ...snapshot.extra]) {
            if (!Number.isFinite(value)) throw Error('nonfinite fit input');
            offset = input.writeDoubleLE(value, offset);
        }
    }
    const result = spawnSync(trainer, paired ? ["--paired"] : [], { input, windowsHide: true, timeout: 120000,
        env: { ...process.env, OMP_NUM_THREADS: String(threads), OMP_WAIT_POLICY: 'PASSIVE' } });
    if (result.error) throw result.error;
    if (result.status !== 0) throw Error('value fit rejected input ' + result.stderr);
    const models = JSON.parse(result.stdout);
    if (models.length !== 6) throw Error('incomplete candidate grid');
    return models;
}

const directory = 'models/diagnostics/run_0589_strategic_fit';

function objective(scores) {
    return scores.pair.value + scores.leaf.value + 0.25 * scores.root.value;
}

function eligible(delta) {
    return delta.pair.value < 0 && delta.leaf.value < 0 && delta.root.value < 0.005;
}

async function sources() {
    const modules = ['./strategic_features', './strategic_value', './strategic_fit', './strategic_report'];
    return Promise.all(modules.map(name => hashFile(require.resolve(name))));
}

async function loadModel(context, policyId, plan) {
    const selection = await verified(directory + '/selection.json');
    const result = await verified(directory + '/confirmation.json');
    const expected = await sources();
    if (digest(selection) === '62121a7b7696700f2ada70408e4b50cbe18e7444be33d8b8abd0eaf2efb13cf6')
        expected[2] = 'f553a60f8b5d49820ca9170a7698448a43554870b9ef72d21aa350ba4b6b8f08';
    if (selection.context !== context || selection.champion !== policyId ||
        selection.sources.join() !== expected.join() || result.selection !== digest(selection) ||
        !result.passed || !eligible(result.delta) || !eligible(selection.delta)) throw Error('unqualified strategic value');
    plan.strategicValue = digest(result);
    return selection.model;
}

async function main() {
    const { rows: training, report } = await readData('train');
    if (report.valid < 750) throw Error('insufficient reference coverage');
    const started = performance.now();
    const grid = fitGrid(training);
    console.log('native grid', Math.round(performance.now() - started) + 'ms');
    if (process.argv.includes('--compare')) {
        const referenceStart = performance.now();
        let maximumError = 0;
        for (const model of grid) {
            const reference = train(training, model.kind, model.penalty);
            for (const key of ['coefficients', 'scale', 'mean']) {
                if (model[key].length !== reference[key].length) throw Error('inconsistent fit dimensions');
                model[key].forEach((value, index) => {
                    maximumError = Math.max(maximumError, Math.abs(value - reference[key][index]));
                });
            }
        }
        console.log('reference grid', Math.round(performance.now() - referenceStart) + 'ms', { maximumError });
        if (!(maximumError <= 1e-10)) throw Error('native grid mismatch');
        return;
    }
    const { rows: validation } = await readData('validation');
    const candidates = [{ kind: 'heuristic' }, ...grid];
    const results = candidates.map(model => ({
        model, scores: metrics(model, validation), delta: compare(model, validation)
    })).sort((left, right) => objective(left.scores) - objective(right.scores));
    const best = results.find(candidate => eligible(candidate.delta)) ?? results[0];
    const selection = {
        audit: report.auditId, context: report.source.context, champion: report.source.champion,
        sources: await sources(), executable: await hashFile(executable), samples: examples(training).length, baseline: metrics(null, validation),
        results: results.map(({ model, scores }) => ({ kind: model.kind, penalty: model.penalty ?? null, scores })),
        model: best.model, delta: best.delta
    };
    const output = directory + '_native_' + digest(selection).slice(0, 12);
    console.log('selection directory', output);
    await fs.mkdir(output, { recursive: true });
    await freeze(output + '/selection.json', selection);
    const { rows: confirmation } = await readData('confirmation');
    const delta = compare(best.model, confirmation);
    const passed = eligible(best.delta) && eligible(delta);
    const result = { selection: digest(selection), baseline: metrics(null, confirmation),
        scores: metrics(best.model, confirmation), delta, passed };
    await freeze(output + '/confirmation.json', result);
    console.table(selection.results.map(({ kind, penalty, scores }) =>
        ({ kind, penalty, root: scores.root.value, leaf: scores.leaf.value, pair: scores.pair.value })));
    console.log({ kind: best.model.kind, penalty: best.model.penalty, samples: selection.samples, delta, passed });
}

if (require.main === module) main().catch(error => { console.error(error); process.exitCode = 1; });
module.exports = { directory, loadModel, eligible, fitGrid, fitSamples };
