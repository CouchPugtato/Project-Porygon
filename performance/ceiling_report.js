'use strict';

const { verified } = require('./native');
const { freeze } = require('./matched_scale');
const { load } = require('./champions');
const { estimate } = require('./rollout_report');
const { digest } = require('../tools/entity_trial');
const positions = require('./ceiling_positions');
const audit = require('./ceiling_audit');
const runner = require('./ceiling_runner');
const replies = require('./ceiling_replies');

function contrast(rows, variant, baseline) {
    const deltas = [], changes = [];
    for (const row of rows) {
        const chosen = row.choices[variant], control = row.choices[baseline];
        if (row.invalid || chosen === undefined || control === undefined) continue;
        if (chosen === control) deltas.push(0);
        else {
            const values = [row.values[chosen], row.values[control]];
            if (!values.every(Number.isFinite)) throw Error('missing paired values');
            changes.push(values[0] - values[1]);
            deltas.push(changes.at(-1));
        }
    }
    return { variant, baseline, gain: estimate(deltas), changed: estimate(changes) };
}

function summarize(rows) {
    const hidden = {};
    for (const name of ['moves', 'ability', 'item', 'speed', 'stats', 'reserves']) {
        const values = rows.flatMap(row => row.hidden?.[name] ?? []);
        hidden[name] = { count: values.length, probability: estimate(values)?.value,
            covered: estimate(values.map(value => Number(value > 0)))?.value };
    }
    const valid = rows.filter(row => !row.invalid);
    const coverage = rows.filter(row => row.responseCovered !== undefined);
    const contrasts = audit.modes.map(mode => contrast(rows, mode, 'played'));
    for (const mode of audit.modes.slice(1)) {
        contrasts.push(contrast(rows, mode, ['deep', 'committed'].includes(mode) ? 'exact' : 'public'));
    }
    const reasons = Object.groupBy(rows.filter(row => row.invalid), row => row.invalid);
    return { count: rows.length, valid: valid.length, hidden, contrasts,
        failures: Object.fromEntries(Object.entries(reasons).map(([name, group]) => [name, group.length])),
        responseCoverage: estimate(coverage.map(row => Number(row.responseCovered))),
        responseMatch: estimate(coverage.map(row => row.responseMatch)) };
}

async function read(count) {
    const source = await positions.identity(await load('run_0591'));
    const identity = await runner.identity(source);
    const semantic = await verified(replies.directory + '/report_' + count + '.json');
    if (semantic.source !== source || semantic.count !== count) throw Error('incorrect semantic comparison');
    const rows = [];
    for (const draw of positions.draws.slice(0, count)) {
        const saved = await verified(audit.directory + '/' + draw.i + '.json');
        if (saved.id !== identity || digest(saved.draw) !== digest(draw) ||
            saved.result.scope !== positions.scope || saved.result.trainingEligible !== false)
            throw Error('different diagnostic protocol');
        const response = await verified(replies.directory + '/' + draw.i + '.json');
        if (response.id !== semantic.identity || digest(response.draw) !== digest(draw)) throw Error('incorrect reply order');
        rows.push({ ...saved.result, split: draw.split, opponent: draw.opponent,
            responseCovered: response.result.covered, responseMatch: response.result.match });
    }
    return { identity, rows };
}

async function main(count) {
    const { identity, rows } = await read(count);
    const summary = summarize(rows);
    const groups = key => Object.fromEntries(Object.entries(Object.groupBy(rows, row => row[key]))
        .map(([name, group]) => [name, summarize(group)]));
    if (count === positions.draws.length) {
        const report = await verified(audit.directory + '/report_' + count + '.json');
        if (report.auditId !== identity || report.valid !== summary.valid) throw Error('unverified ceiling results');
        await freeze(audit.directory + '/analysis.json', { identity, scope: positions.scope, trainingEligible: false,
            summary, phases: groups('phase'), opponents: groups('opponent'), splits: groups('split') });
    }
    console.log(summary.valid, summary.failures, summary.hidden, summary.responseCoverage, summary.responseMatch);
    for (const row of summary.contrasts) console.log(row.variant, row.baseline, row.gain?.n, row.changed?.n,
        row.gain?.value, row.gain?.approximate95);
}

if (require.main === module) main(Number(process.argv[2] ?? 2000)).catch(error => { console.error(error); process.exitCode = 1; });
module.exports = { contrast, summarize, read };
