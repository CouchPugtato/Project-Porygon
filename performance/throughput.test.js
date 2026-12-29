'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const os = require('node:os');
const { adaptiveWidth, resources } = require('./scheduler');
const { validate, train } = require('./run');
const { stage } = require('./opponent_games');
const { fitGrid } = require('./strategic_fit');
const { train: reference } = require('./strategic_value');
const { Resident, executable } = require('./resident');
const { digest, read } = require('../tools/entity_trial');
const capacity = require('./throughput.json');
const settings = require('./trial.json');
const native = path.resolve('build-local/throughput', path.basename(executable));
const integration = process.env.PORYGON_THROUGHPUT_TESTS === '1';

test('worker count grows under light load and retreats on saturation or deadline misses', () => {
    let ticks = 0;
    const read = () => ({ total: ticks += 100, idle: ticks * 0.7, memory: 40 });
    const controller = adaptiveWidth(8, { ...capacity, initialWorkers: 4 }, read);
    const start = performance.now();
    controller.finish(10, false, start + 10000);
    assert.equal(controller.width, 5);
    controller.finish(9, false, start + 20000);
    assert.equal(controller.width, 4);
    controller.finish(1, true, start + 21000);
    assert.equal(controller.width, 2);
    controller.finish(20, false, start + 31000);
    assert.equal(controller.width, 2);
});

test('resource limits constrain wide jobs and reject unsupported batches', async () => {
    validate({ ...settings, seedWorkers: 3, batch: 4, evaluationWorkers: 20 });
    for (const options of [{ batch: 5 }, { evaluationWorkers: 21 }, { seedWorkers: 4 }])
        assert.throws(() => validate({ ...settings, ...options }));
    await assert.rejects(resources({ ...capacity, reserveGiB: 1000 }), /reserve/);
});

test('collection resume preserves order and refuses corrupt or duplicate records', async context => {
    const directory = await fs.mkdtemp(path.join(os.tmpdir(), 'position-check-'));
    context.after(() => fs.rm(directory, { recursive: true, force: true }));
    const draws = Array.from({ length: 7 }, (_, index) => ({ i: index }));
    const collect = async draw => draw.i;
    await stage(directory, 'same', draws.slice(0, 3), collect, 2);
    const restored = await stage(directory, 'same', draws, async draw => {
        assert.ok(draw.i >= 3);
        return draw.i;
    }, 3);
    assert.deepEqual(restored.map(row => row.result), draws.map(draw => draw.i));
    await assert.rejects(stage(directory, 'other', draws, collect, 1), /wrong game/);
    await assert.rejects(stage(directory, 'same', [draws[0], draws[0]], collect, 1), /indices/);
    await fs.writeFile(path.join(directory, '0.json'), 'null');
    await assert.rejects(stage(directory, 'same', draws, collect, 1), /invalid record/);
});

test('native grid agrees with each reference fit and stays deterministic across threads', { skip: !integration }, () => {
    const rows = [0, 1, 0, 1].map((outcome, index) => ({ reference: {
        outcome, root: { score: 0.3 + index / 10, baseline: [1, index], extra: [outcome] }
    } }));
    const models = fitGrid(rows, 1);
    assert.deepEqual(fitGrid(rows, 6), models);
    for (const model of models) {
        const expected = reference(rows, model.kind, model.penalty);
        for (const [index, coefficient] of expected.coefficients.entries())
            assert.ok(Math.abs(coefficient - model.coefficients[index]) < 1e-12);
    }
    rows[0].reference.root.score = NaN;
    assert.throws(() => fitGrid(rows), /nonfinite/);
});

test('reused native buffers restore exact training checkpoints across an interruption', { skip: !integration }, async context => {
    const directory = await fs.mkdtemp(path.join(os.tmpdir(), 'buffer-check-'));
    context.after(() => fs.rm(directory, { recursive: true, force: true }));
    const { parents, teams } = await read(settings.source);
    const config = { ...settings, batch: 4, decisions: 180, snapshotBatches: 1, tacticalPercent: 0 };
    const lane = { index: 0, wait: 0, check: async () => 0 };
    const plan = { teams, config, id: digest(config), options: { executable: native },
        file: name => path.join(directory, name) };
    let checks = 0;
    await assert.rejects(train(plan, parents[0], { ...lane, check: async () => {
        if (++checks === 2) throw Error('interrupted');
        return 0;
    } }), /interrupted/);
    const resumed = await train(plan, parents[0], lane);
    const baseline = await train({ ...plan, options: {}, file: name => plan.file('before_' + name) }, parents[0], lane);
    assert.equal(resumed.model.sha256, baseline.model.sha256);
});

test('expanded native options retain order and targeting across repeated battles', { skip: !integration }, async () => {
    const { parents } = await read(settings.source);
    async function capture(binary) {
        const worker = new Resident(parents[0], 1, 'cpu', null, { executable: binary });
        const messages = [];
        try {
            await worker.receive(-1, 'ready');
            worker.send('expanded');
            const receive = worker.receive.bind(worker);
            worker.receive = async (...args) => {
                const response = await receive(...args);
                if (response.type === 'action') messages.push(digest(response));
                return response;
            };
            for (let index = 0; index < 4; index++)
                await worker.game(0, null, 'native', 92005501, index, 'random');
            assert.ok(messages.length > 4);
            return messages;
        } finally { await worker.close(); }
    }
    assert.deepEqual(await capture(native), await capture('build-local/live-expanded/resident.exe'));
});

test('battle worker keeps a single outstanding request and shuts down cleanly', async () => {
    const { Worker } = require('node:worker_threads');
    const { battleWorker } = require('./review_match');
    const thread = new Worker(`
        const { parentPort } = require('node:worker_threads');
        parentPort.on('message', group => {
            if (!group) return parentPort.close();
            parentPort.postMessage('saved');
            parentPort.postMessage(group.games);
        });
    `, { eval: true });
    const worker = battleWorker(thread, 0, Date.now() + 5000);
    try {
        const first = worker.play({ games: [1] });
        assert.throws(() => worker.play({ games: [2] }), /unavailable/);
        assert.deepEqual(await first, [1]);
        assert.deepEqual(await worker.play({ games: [3] }), [3]);
    } finally { await worker.close(); }
});

test('a stalled worker exits before the group can be reassigned', async () => {
    const { Worker } = require('node:worker_threads');
    const { battleWorker } = require('./review_match');
    const thread = new Worker('setInterval(() => {}, 1000)', { eval: true });
    const worker = battleWorker(thread, 0, Date.now() + 3000, 100);
    assert.equal(await worker.play({ games: [] }), null);
    assert.equal(thread.threadId, -1);
    await worker.close();
});

test('an unexpected worker exit fails the group', async () => {
    const { Worker } = require('node:worker_threads');
    const { battleWorker } = require('./review_match');
    const thread = new Worker('process.exit(1)', { eval: true });
    const worker = battleWorker(thread, 1, Date.now() + 5000);
    await assert.rejects(worker.play({ games: [] }), /unexpectedly/);
    await worker.close();
});
