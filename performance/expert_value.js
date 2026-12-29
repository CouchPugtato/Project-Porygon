'use strict';

const { spawn } = require('node:child_process');
const { createInterface } = require('node:readline');
const { once } = require('node:events');
const { estimate } = require('./rollout_report');
const { hashFile } = require('../tools/tactical_teacher_smoke');

function encodeView(view) {
    if (!view.request || !Array.isArray(view.log) || view.side !== view.request.side.id) throw Error('invalid perspective');
    const lines = [];
    for (const line of view.log) if (line) lines.push(JSON.stringify({ type: 'event', line, seq: lines.length + 1 }));
    lines.push(JSON.stringify({ type: 'request', request_id: lines.length + 1, payload: view.request }));
    return lines.join('\n') + '\n';
}

async function evaluator(model, threads = 1) {
    if (!Number.isInteger(threads) || threads < 1 || threads > 4) throw Error('invalid value thread count');
    if (await hashFile(model.checkpoint) !== model.sha256) throw Error('changed value checkpoint');
    const child = spawn('build-local/throughput/expert_value.exe', [model.checkpoint, model.contract, String(threads)],
        { windowsHide: true, env: { ...process.env, OMP_WAIT_POLICY: 'PASSIVE' } });
    const lines = createInterface({ input: child.stdout });
    const closed = once(child, 'close').then(([status]) => status, () => -1);
    let failure, pending = false;
    child.on('error', error => { failure = error; });
    child.stdin.on('error', error => { failure = error; });
    const output = lines[Symbol.asyncIterator]();

    async function predict(views) {
        if (pending || !views.length || views.length > 32) throw Error('invalid value batch');
        if (failure || child.exitCode !== null) throw failure ?? Error('closed value evaluator');
        const request = views.length + '\n' + views.map(encodeView).join('');
        pending = true;
        const timer = setTimeout(() => child.kill(), 30000);
        try {
            child.stdin.write(request);
            const response = await output.next();
            if (response.done) throw failure ?? Error('value inference failed');
            const scores = JSON.parse(response.value);
            if (!Array.isArray(scores) || scores.length !== views.length ||
                scores.some(score => !Number.isFinite(score) || score < 0 || score > 1))
                throw Error('invalid value response');
            return scores;
        } finally {
            clearTimeout(timer);
            pending = false;
        }
    }

    async function close() {
        child.stdin.end();
        const timer = setTimeout(() => child.kill(), 3000);
        try {
            if (await closed !== 0) throw failure ?? Error('value evaluator stopped unexpectedly');
        } finally {
            clearTimeout(timer);
        }
    }
    return { predict, close };
}

function calibration(rows) {
    if (!rows.length) return null;
    const bins = Array.from({ length: 10 }, () => ({ count: 0, predicted: 0, observed: 0 }));
    let brier = 0, continuation = 0, verified = 0;
    for (const { predicted, actual, rollout } of rows) {
        if (!(predicted >= 0 && predicted <= 1 && actual >= 0 && actual <= 1)) throw Error('invalid value observation');
        const bin = bins[Math.min(9, Math.floor(10 * predicted))];
        bin.count++;
        bin.predicted += predicted;
        bin.observed += actual;
        brier += (predicted - actual) ** 2;
        if (rollout !== undefined) {
            continuation += (predicted - rollout) ** 2;
            verified++;
        }
    }
    const error = bins.reduce((sum, bin) => sum + Math.abs(bin.predicted - bin.observed), 0);
    return { count: rows.length, brier: brier / rows.length, calibrationError: error / rows.length,
        continuationMse: verified ? continuation / verified : null,
        bins: bins.filter(bin => bin.count).map(bin => ({ count: bin.count, predicted: bin.predicted / bin.count,
            observed: bin.observed / bin.count })) };
}

async function predict(model, positions) {
    const reader = await evaluator(model, 2);
    const scores = [];
    try {
        for (let first = 0; first < positions.length; first += 32) {
            const views = positions.slice(first, first + 32).map(row => row.position.view);
            scores.push(...await reader.predict(views));
        }
    } finally {
        await reader.close();
    }
    return scores;
}

function compareValues(positions, scores, baseline) {
    if (positions.length !== scores.length || scores.length !== baseline.length) throw Error('incomplete predictions');
    const rows = positions.map((row, index) => ({ phase: row.position.phase, roster: row.roster,
        actual: row.outcome, predicted: scores[index], reference: baseline[index], rollout: row.verification?.continuation }));
    const phases = Object.fromEntries(Object.entries(Object.groupBy(rows, row => row.phase))
        .map(([phase, group]) => [phase, calibration(group)]));
    const simulated = rows.filter(row => row.rollout !== undefined);
    const reference = simulated.map(row => ({ ...row, predicted: row.reference }));
    const teams = Object.values(Object.groupBy(simulated, row => row.roster));
    const averageGain = teams.map(group => group.reduce((sum, row) =>
        sum + (row.actual - row.reference) ** 2 - (row.actual - row.predicted) ** 2, 0) / group.length);
    return { all: calibration(rows), phases, moves: calibration(simulated), incumbent: calibration(reference),
        brierGainByRoster: estimate(averageGain) };
}

module.exports = { evaluator, calibration, encodeView, predict, compareValues };
