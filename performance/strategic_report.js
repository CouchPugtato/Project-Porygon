'use strict';

const { verified } = require('./native');
const { freeze } = require('./matched_scale');
const { canonical } = require('./expanded_actions');
const { estimate } = require('./rollout_report');
const positions = require('./strategic_positions');
const audit = require('./strategic_audit');

function historicalRank(position, alternative) {
    const searches = position.searches.filter(search => search.commands.some(command =>
        canonical(command) === canonical(alternative)) && search.commands.some(command =>
        canonical(command) === canonical(position.record.detail.played)));
    if (!searches.length) return null;
    const depth = Math.max(...searches.map(search => search.depth));
    const deepest = searches.filter(search => search.depth === depth);
    const score = command => deepest.reduce((total, search) => {
        const index = search.commands.findIndex(candidate => canonical(candidate) === canonical(command));
        return total + search.scores[index] * search.weight;
    }, 0);
    return score(alternative) - score(position.record.detail.played);
}

function diagnose(position, reference) {
    if (reference.invalid) return { phase: position.phase, invalid: reference.invalid };
    const [played, alternative] = reference.pair;
    const margin = historicalRank(position, alternative);
    const first = reference.screen.ranking;
    const shallow = first.find(row => row.command === alternative).value - first.find(row => row.command === played).value;
    const gains = reference.confirmation.map(panel => panel.gain);
    const gain = (gains[0] + gains[1]) / 2;
    const repeated = gains.every(value => value > 0);
    const conflict = gains[0] * gains[1] < 0;
    const shortlist = position.shortlist.some(command => canonical(command) === canonical(alternative));
    let stage;
    if (margin === null) stage = shortlist ? 'allocation' : 'generation';
    else if (margin > 0) stage = 'selection';
    else if (shallow <= 0) stage = 'evaluation';
    else stage = 'simulation';
    return { phase: position.phase, stage, gap: reference.gap, gain, gains, conflict, repeated, shallow,
        searched: position.searches.length > 0, margin, changed: reference.gap > 0,
        action: alternative.includes('switch') ? 'switch' : alternative.includes('terastallize') ? 'tera' : 'move' };
}

function summarize(rows) {
    const selected = rows.filter(row => row.gap >= 0.05);
    return {
        count: rows.length,
        disagreements: rows.filter(row => row.changed).length,
        candidates: selected.length,
        repeatedWins: selected.filter(row => row.repeated).length,
        opposingSigns: selected.filter(row => row.conflict).length,
        expectedGain: estimate(selected.map(row => row.gain)),
        gainPerDecision: estimate(rows.map(row => row.gap >= 0.05 ? row.gain : 0)),
        repeats: [0, 1].map(index => estimate(selected.map(row => row.gains[index])))
    };
}

function breakdown(decisions) {
    const valid = decisions.filter(row => !row.invalid);
    const groups = key => Object.fromEntries(Object.entries(Object.groupBy(valid, row => row[key]))
        .map(([label, rows]) => [label, summarize(rows)]));
    return { attempted: decisions.length, coverage: valid.length / decisions.length, overall: summarize(valid),
        phases: groups('phase'), stages: groups('stage'), actions: groups('action'), searched: groups('searched'),
        uncertainty: { conflictingPanels: valid.filter(row => row.conflict).length,
            averageAbsoluteSpread: estimate(valid.map(row => Math.abs(row.gains[0] - row.gains[1]))) } };
}

async function readData(split) {
    const report = await verified(audit.directory + '/report_1000.json');
    const rows = [];
    for (let index = 0; index < report.count; index++) {
        const draw = positions.schedule(index);
        if (split && split !== draw.split) continue;
        const source = await verified(positions.directory + '/' + index + '.json');
        const reference = await verified(audit.directory + '/' + index + '.json');
        if (source.id !== report.source.collectionId || reference.id !== report.auditId ||
            source.draw.i !== index || reference.draw.i !== index) throw Error('mismatched decision');
        rows.push({ draw, position: source.result, reference: reference.result });
    }
    return { rows, report };
}

async function main() {
    const { rows, report } = await readData();
    const decisions = rows.map(({ position, reference }) => diagnose(position, reference));
    const summary = breakdown(decisions);
    await freeze(audit.directory + '/diagnosis.json', { auditId: report.auditId, decisions, summary });
    console.log(summary.overall);
    for (const [label, group] of Object.entries({ ...summary.stages, ...summary.phases }))
        console.log(label, group.count, group.candidates, group.repeatedWins, group.expectedGain);
    console.log(summary.uncertainty);
}

if (require.main === module) main().catch(error => { console.error(error); process.exitCode = 1; });
module.exports = { readData, diagnose, breakdown };
