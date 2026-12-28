'use strict';

const { mkdir } = require('node:fs/promises');
const { dirname } = require('node:path');

const { verified } = require('./native');
const { freeze } = require('./matched_scale');
const { digest } = require('../tools/entity_trial');
const { hashFile } = require('../tools/tactical_teacher_smoke');
const { estimate } = require('./rollout_report');
const { canonical } = require('./expanded_actions');
const { fit, actionFeatures, shortlist } = require('./candidate_ranker');
const positions = require('./candidate_positions');
const audit = require('./candidate_audit');

const file = 'models/diagnostics/run_0597_candidate_fit/report.json';

function examples(position, ranking) {
    const features = actionFeatures(position.view, position);
    return ranking.map(row => ({ inputs: features(row.command), value: row.value }));
}

function evaluate(rows, model) {
    const recall = [], value = [], sizes = [], confirmed = [];
    for (const { position, ranking } of rows) {
        const { view, record, phase } = position;
        const played = record.detail.teacher;
        const proposals = { ...position, commands: [played, record.detail.raw, ...position.pool.map(row => row.command)].slice(0, 8) };
        const commands = shortlist(model, view, proposals, played, [], phase === 'late' ? 5 : 6);
        const included = new Set(commands.map(canonical));
        const best = ranking.screen[0];
        const retained = ranking.screen.find(row => included.has(canonical(row.command)));
        if (!retained) throw Error('no comparable action');
        sizes.push(included.size);
        recall.push(Number(included.has(canonical(best.command))));
        value.push(retained.value - best.value);
        if (ranking.gap >= 0.05 && ranking.gains.every(gain => gain > 0))
            confirmed.push(Number(included.has(canonical(ranking.alternative))));
    }
    return { recall: estimate(recall), valueGap: estimate(value), confirmedRecall: estimate(confirmed),
        meanWidth: estimate(sizes)?.value };
}

function diagnosis(rows) {
    const flagged = rows.filter(row => row.ranking.gap >= 0.05);
    const missed = flagged.filter(({ position, ranking }) => !position.searched.includes(canonical(ranking.alternative)));
    const summarize = group => ({ count: group.length,
        repeated: group.filter(row => row.ranking.gains.every(gain => gain > 0)).length,
        gain: estimate(group.map(row => (row.ranking.gains[0] + row.ranking.gains[1]) / 2)) });
    return { valid: rows.length, flagged: summarize(flagged), missed: summarize(missed),
        unlisted: summarize(missed.filter(({ position, ranking }) =>
            !position.shortlist.map(canonical).includes(canonical(ranking.alternative)))) };
}

async function readRows(report, draws) {
    const rows = [];
    for (const draw of draws) {
        const position = await verified(positions.directory + '/' + draw.i + '.json');
        const ranking = await verified(audit.directory + '/' + draw.i + '.json');
        if (position.id !== report.source.collectionId || ranking.id !== report.auditId ||
            digest(position.draw) !== digest(draw) || digest(ranking.draw) !== digest(draw))
            throw Error('inconsistent ranking source');
        if (!ranking.result.invalid) rows.push({ split: draw.split, position: position.result, ranking: ranking.result });
    }
    return rows;
}

async function main() {
    const report = await verified(audit.directory + '/report_1000.json');
    const rows = await readRows(report, positions.draws);
    if (rows.length !== report.valid || rows.length < 750) throw Error('insufficient audit coverage');
    const { train, validation, confirmation } = Object.groupBy(rows, row => row.split);
    const groups = train.flatMap(({ position, ranking }) =>
        [examples(position, ranking.screen), examples(position, ranking.review)]);
    const trials = [];
    for (const penalty of [0.005, 0.05, 0.2]) {
        const model = fit(groups, penalty);
        for (const slots of [1, 2, 3]) {
            const variant = { ...model, slots };
            trials.push({ model: variant, metrics: evaluate(validation, variant) });
        }
    }
    trials.sort((first, second) => second.metrics.valueGap.value - first.metrics.valueGap.value);
    const model = trials[0].model;
    const comparison = group => ({ baseline: evaluate(group, null), learned: evaluate(group, model) });
    const result = { source: digest(report), champion: report.source.champion, audit: diagnosis(rows),
        training: train.length, validation: comparison(validation), confirmation: comparison(confirmation),
        model, implementation: await hashFile(require.resolve('./candidate_ranker')) };
    await mkdir(dirname(file), { recursive: true });
    await freeze(file, result);
    console.log(JSON.stringify({ ...result, model: { slots: model.slots, penalty: model.penalty } }));
}

if (require.main === module) main().catch(error => { console.error(error); process.exitCode = 1; });
module.exports = { file, examples, evaluate, diagnosis, readRows };
