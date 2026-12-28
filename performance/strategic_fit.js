'use strict';

const { readData } = require('./strategic_report');
const { train, metrics, compare, examples } = require('./strategic_value');
const { freeze } = require('./matched_scale');
const { verified } = require('./native');
const { digest } = require('../tools/entity_trial');
const { hashFile } = require('../tools/tactical_teacher_smoke');
const fs = require('node:fs/promises');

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
    if (selection.context !== context || selection.champion !== policyId ||
        selection.sources.join() !== (await sources()).join() || result.selection !== digest(selection) ||
        !result.passed || !eligible(result.delta) || !eligible(selection.delta)) throw Error('unqualified strategic value');
    plan.strategicValue = digest(result);
    return selection.model;
}

async function main() {
    const { rows: training, report } = await readData('train');
    const { rows: validation } = await readData('validation');
    if (report.valid < 750) throw Error('insufficient reference coverage');
    const candidates = [{ kind: 'heuristic' }];
    for (const kind of ['refit', 'matchup']) {
        for (const penalty of [0.05, 0.3, 1]) candidates.push(train(training, kind, penalty));
    }
    const results = candidates.map(model => ({
        model, scores: metrics(model, validation), delta: compare(model, validation)
    })).sort((left, right) => objective(left.scores) - objective(right.scores));
    const best = results.find(candidate => eligible(candidate.delta)) ?? results[0];
    const selection = {
        audit: report.auditId, context: report.source.context, champion: report.source.champion,
        sources: await sources(), samples: examples(training).length, baseline: metrics(null, validation),
        results: results.map(({ model, scores }) => ({ kind: model.kind, penalty: model.penalty ?? null, scores })),
        model: best.model, delta: best.delta
    };
    await fs.mkdir(directory, { recursive: true });
    await freeze(directory + '/selection.json', selection);
    const { rows: confirmation } = await readData('confirmation');
    const delta = compare(best.model, confirmation);
    const passed = eligible(best.delta) && eligible(delta);
    const result = { selection: digest(selection), baseline: metrics(null, confirmation),
        scores: metrics(best.model, confirmation), delta, passed };
    await freeze(directory + '/confirmation.json', result);
    console.table(selection.results.map(({ kind, penalty, scores }) =>
        ({ kind, penalty, root: scores.root.value, leaf: scores.leaf.value, pair: scores.pair.value })));
    console.log({ kind: best.model.kind, penalty: best.model.penalty, samples: selection.samples, delta, passed });
}

if (require.main === module) main().catch(error => { console.error(error); process.exitCode = 1; });
module.exports = { directory, loadModel, eligible };
