'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const { publish } = require('../tools/entity_trial');
const { queue, select, restore, report } = require('./experiments');
const { pressure, statistics } = require('./telemetry');
const { configure } = require('./offline_search');
const config = require('./experiments.json');
const limits = require('./throughput.json');

test('offline search retains branch counts and isolates live budgets', () => {
    const live = { decisionMs: 300, rebuildMs: 100, gameMs: 5000, rollouts: 4 };
    const offline = { ...live };
    configure(offline);
    assert.equal(live.decisionMs, 300);
    assert.equal(offline.rollouts, 4);
    for (const name of ['decisionMs', 'rebuildMs', 'gameMs']) assert.equal(offline[name], Infinity);
});

test('six data streams stay independent of queue width', () => {
    const tasks = queue(config);
    assert.deepEqual(tasks, queue({ ...config, maxWorkers: 2 }));
    const streams = tasks.filter(task => task.kind === 'train');
    assert.equal(new Set(streams.map(task => task.seed)).size, 6);
    assert.throws(() => queue({ ...config, jobs: [...config.jobs, config.jobs[0]] }), /duplicate/);
    assert.throws(() => queue({ ...config, seconds: 7201 }), /seconds/);
    assert.throws(() => queue({ ...config, jobs: [{ ...config.jobs[1], games: 3 }] }), /unpaired/);
    assert.throws(() => queue({ ...config, run: '../unsafe' }), /run/);
});

test('priority favors evaluation while admitting all three workloads', () => {
    const pending = queue(config);
    const active = [];
    while (active.length < 3) {
        const next = select(pending, active, new Set());
        pending.splice(pending.indexOf(next), 1);
        active.push(next);
    }
    assert.deepEqual(active.map(task => task.kind), ['evaluate', 'train', 'collect']);
    const gpu = queue(config, ['card'])[0];
    assert.equal(select([gpu], [], new Set(['card'])), undefined);
    assert.equal(select([gpu], [gpu], new Set()), undefined);
});

test('aggregate admission uses percentages and free memory reserve', () => {
    const idle = { cpu: 20, memory: 20, freeGiB: 45 };
    assert.equal(pressure(idle, limits), null);
    assert.equal(pressure({ ...idle, cpu: 85 }, limits), 'cpu');
    assert.equal(pressure({ ...idle, freeGiB: 9 }, limits), 'memory');
    assert.equal(pressure({ ...idle, memory: 80 }, limits), 'memory');
    assert.equal(pressure({ ...idle, cpu: null }, limits), 'unavailable');
    assert.equal(pressure(idle, { ...limits, gpus: [0] }), 'gpu');
    assert.equal(pressure({ ...idle, gpu0: 90 }, { ...limits, gpus: [0] }), 'gpu');
});

test('missing samples are excluded from averages and peaks', () => {
    const samples = [{ usage: { cpu: null, diskBusy: 0 } }, { usage: { cpu: 12, diskBusy: 20 } }];
    assert.deepEqual(statistics(samples).cpu, { count: 1, min: 12, peak: 12, mean: 12 });
    assert.equal(statistics(samples).diskBusy.mean, 10);
});

test('restart skips only matching durable results and verifies checkpoints', async context => {
    const directory = await fs.mkdtemp(path.join(os.tmpdir(), 'queue-'));
    context.after(() => fs.rm(directory, { recursive: true, force: true }));
    const tasks = queue(config);
    const task = tasks.at(-1);
    assert.equal((await restore(tasks, directory, 'plan')).size, 0);
    await publish(task.file, { id: task.id, seconds: 3, result: { score: 1, decisions: 7, games: 1, fingerprint: 'match' } });
    const completed = await restore(tasks, directory, 'plan');
    assert.equal(completed.size, 1);
    assert.equal(report(config, tasks, completed, [], 1, 0).status, 'paused');
    await assert.rejects(restore(queue(config), directory, 'other'), /invalid resume/);
    const first = tasks[0];
    await publish(first.file, { id: first.id, seconds: 1, result: { decisions: 1, fingerprint: 'model', model: { checkpoint: task.file, sha256: 'wrong' } } });
    await assert.rejects(restore(tasks, directory, 'plan'), /changed checkpoint/);
});

test('replay fingerprints distinguish default commands and ignore timings', () => {
    const { fingerprint } = require('./throughput');
    const record = { turn: 2, detail: { played: 'move 1' }, ms: 300 };
    const expected = fingerprint(1, [record]);
    assert.equal(fingerprint(1, [{ ...record, ms: 25 }]), expected);
    assert.notEqual(fingerprint(1, [{ ...record, detail: { played: 'move 2' } }]), expected);
    assert.notEqual(fingerprint(0, [record]), expected);
});
