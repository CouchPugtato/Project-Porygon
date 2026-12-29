'use strict';

const path = require('node:path');
const fs = require('node:fs/promises');
const { on } = require('node:events');
const { spawn } = require('node:child_process');
const { parentPort, workerData } = require('node:worker_threads');
const { digest } = require('../tools/entity_trial');
const { hashFile } = require('../tools/tactical_teacher_smoke');

const executable = path.resolve('build-local/throughput/expert_fit.exe');
const metrics = { policy: 'nll', preference: 'preference_loss', value: 'brier' };

function summarize(objective, rows, counts) {
    const parent = rows.find(row => row.split === 'parent');
    const best = rows.at(-1);
    const validation = rows.filter(row => row.split === 'validation');
    const metric = metrics[objective];
    if (!parent || best?.split !== 'holdout' || !validation.length || parent.count !== counts[2] ||
        best.count !== counts[2] || rows.some(row => !Number.isFinite(row[metric])) ||
        validation.some(row => row.count !== counts[1]) ||
        best.epoch !== validation.reduce((chosen, row) => row[metric] < chosen[metric] ? row : chosen).epoch)
        throw Error('incomplete or inconsistent fit');
    const ranking = row => row.ranked ? row.correct / row.ranked : null;
    const primary = best[metric] < parent[metric];
    const improved = best.epoch > 0 && primary && (objective === 'value'
        ? best.continuation_mse < parent.continuation_mse && best.calibration_error <= parent.calibration_error
        : best.ranked > 0 && ranking(best) > ranking(parent) && best.regret < parent.regret);
    return { parent, best, metric, improved, rankingBefore: ranking(parent), rankingAfter: ranking(best) };
}

async function fit(task) {
    const { input, parent, seed, objective, epochs, contract } = task;
    const target = await fs.mkdtemp(path.join(workerData.directory, task.key + '_'));
    const checkpoint = path.join(target, 'student.bin');
    const rows = [];
    if (await hashFile(parent.checkpoint) !== parent.sha256) throw Error('parent changed');
    const child = spawn(executable, [parent.checkpoint, parent.contract, ...input, checkpoint, contract,
        objective, String(seed), String(epochs)], { windowsHide: true, env: { ...process.env, OMP_NUM_THREADS: '1' } });
    let output = '', errors = '';
    const timeout = setInterval(() => {
        if (Date.now() >= workerData.deadline - 1000 || Atomics.load(workerData.signal, 0) < 0) child.kill();
        else parentPort.postMessage('saved');
    }, 10000);
    try {
        const status = await new Promise((resolve, reject) => {
            child.stdout.setEncoding('utf8').on('data', chunk => { output += chunk; });
            child.stderr.setEncoding('utf8').on('data', chunk => { errors += chunk; });
            child.once('error', reject);
            child.once('close', resolve);
        });
        if (status !== 0) throw Error(objective + ' fit failed ' + status + ' ' + errors.slice(-800));
    } finally {
        clearInterval(timeout);
    }
    for (const line of output.trim().split(/\r?\n/)) rows.push(JSON.parse(line));
    const summary = summarize(objective, rows, task.counts);
    const sha256 = await hashFile(checkpoint);
    return { objective, seed, summary, rows, model: { checkpoint, sha256, contract, parent: parent.sha256 },
        fingerprint: digest([rows, sha256]), decisions: task.counts[0], games: 0 };
}

async function worker() {
    for await (const [task] of on(parentPort, 'message')) {
        if (!task) break;
        parentPort.postMessage(await fit(task));
    }
}

if (require.main === module && workerData) worker().finally(() => parentPort.close()).catch(error => { throw error; });

module.exports = { summarize };
