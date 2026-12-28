'use strict';

const os = require('node:os');
const { stat } = require('node:fs/promises');
const { setTimeout: delay } = require('node:timers/promises');
const { Worker, workerData, parentPort } = require('node:worker_threads');
const { once } = require('node:events');
const { load } = require('./champions');
const { stage } = require('./opponent_games');
const { resources } = require('./scheduler');
const { verified } = require('./native');
const { freeze } = require('./matched_scale');
const { digest } = require('../tools/entity_trial');
const { hashFile } = require('../tools/tactical_teacher_smoke');
const positions = require('./strategic_positions');
const audit = require('./strategic_audit');

function workerCount(requested, processors = os.availableParallelism()) {
    const limit = Math.min(8, Math.max(1, Math.floor(processors / 4)));
    const count = Number(requested ?? limit);
    if (!Number.isInteger(count) || count < 1 || count > limit)
        throw Error('expected between 1 and ' + limit + ' offline workers');
    return count;
}

async function serve({ source, deadline, cancelled, candidates }) {
    const context = await load(candidates ? 'run_0591' : 'run_0577');
    const evaluator = candidates ? require('./candidate_audit') : audit;
    const { gate } = await resources(require('./trial.json'));
    const active = () => Date.now() < deadline && !Atomics.load(cancelled, 0);
    async function check() {
        if (!active() || await gate.waitForCapacity(active) === false) throw Error('offline audit paused');
        if (os.freemem() < 4 * 1024 ** 3) throw Error('insufficient memory reserve');
    }
    if (context.policy.id !== source.champion || context.ctx.id !== source.context) throw Error('wrong audit policy');
    parentPort.on('message', async draw => {
        try {
            await check();
            const result = await evaluator.evaluate(context, draw, source.collectionId, check);
            parentPort.postMessage({ index: draw.i, result });
        } catch (error) {
            parentPort.postMessage({ error });
        }
    });
}

async function run(count, requestedWorkers, replay = false, candidates = false) {
    const workers = workerCount(requestedWorkers);
    if (!Number.isInteger(count) || count < 1 || count > 1000) throw Error('invalid decision count');
    const collection = candidates ? require('./candidate_positions') : positions;
    const evaluator = candidates ? require('./candidate_audit') : audit;
    const source = candidates ? await candidateSource(collection) : await verified(collection.directory + '/report_1000.json');
    const modules = candidates ? ['./candidate_audit', './strategic_audit', './reply_mix'] :
        ['./strategic_audit', './strategic_features'];
    const auditId = digest([source, ...await Promise.all(modules.map(name => hashFile(require.resolve(name))))]);
    const replayPrefix = candidates ? 'scratch/candidate_audit_' : 'scratch/audit_';
    const directory = replay ? replayPrefix + workers + '_' + count : evaluator.directory;
    const draws = candidates ? collection.draws.slice(0, count) :
        Array.from({ length: count }, (_, index) => positions.schedule(index));
    const started = Date.now();
    const cancelled = new Int32Array(new SharedArrayBuffer(4));
    const options = { workerData: { source, cancelled, candidates, deadline: started + 6900000 } };
    const pool = [];
    let computed = 0;
    try {
        const rows = await stage(directory, auditId, draws, async (draw, check, lane) => {
            if (candidates) {
                await waitForPosition(collection.directory + '/' + draw.i + '.json', options.workerData.deadline, check);
            }
            const worker = pool[lane] ??= new Worker(__filename, options);
            const reply = once(worker, 'message');
            worker.postMessage(draw);
            const [message] = await reply;
            if (message.error) throw message.error;
            if (message.index !== draw.i) throw Error('unexpected decision returned');
            computed++;
            return message.result;
        }, workers);
        const invalid = {};
        for (const row of rows) {
            if (replay) {
                const saved = await verified(evaluator.directory + '/' + row.draw.i + '.json');
                if (digest(row) !== digest(saved)) throw Error('different decision at ' + row.draw.i);
            }
            const reason = row.result.invalid;
            if (reason) invalid[reason] = (invalid[reason] ?? 0) + 1;
        }
        const valid = rows.filter(row => !row.result.invalid).length;
        if (candidates && count === 1000) {
            const filename = collection.directory + '/report_1000.json';
            await waitForPosition(filename, options.workerData.deadline);
            const report = await verified(filename);
            if (report.collectionId !== source.collectionId || report.count !== count) throw Error('different collection');
        }
        await freeze(directory + '/report_' + count + '.json', { auditId, source, count, valid, invalid });
        console.log({ workers, count, computed, valid, replay, seconds: (Date.now() - started) / 1000 });
    } finally {
        Atomics.store(cancelled, 0, 1);
        await Promise.all(pool.map(worker => worker.terminate()));
    }
}

async function waitForPosition(filename, deadline, check) {
    while (Date.now() < deadline) {
        try {
            await stat(filename);
            return;
        } catch (error) {
            if (error.code !== 'ENOENT') throw error;
        }
        await check?.();
        await delay(3000);
    }
    throw Error('timed out waiting for ' + filename);
}

async function candidateSource(collection) {
    const { ctx, policy } = await load('run_0591');
    const collectionId = digest([ctx.id, policy.id, collection.draws, await hashFile(require.resolve('./candidate_positions'))]);
    return { collectionId, champion: policy.id, context: ctx.id };
}

if (require.main === module) {
    const job = workerData ? serve(workerData) :
        run(Number(process.argv[2] ?? 1000), process.argv[3]?.startsWith('--') ? undefined : process.argv[3],
            process.argv.includes('--replay'), process.argv.includes('--candidates'));
    job.catch(error => {
        if (workerData) parentPort.postMessage({ error });
        else console.error(error);
        process.exitCode = 1;
    });
}
module.exports = { workerCount, run };
