'use strict';

const os = require('node:os');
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
    const limit = Math.min(12, Math.max(1, Math.floor(processors / 2)));
    const count = Number(requested ?? Math.min(limit, require('./throughput.json').collectionWorkers));
    if (!Number.isInteger(count) || count < 1 || count > limit)
        throw Error('expected between 1 and ' + limit + ' offline workers');
    return count;
}

async function serve({ source, deadline, cancelled, collecting }) {
    const context = await load('run_0577');
    const { gate, reserve } = await resources(require('./throughput.json'));
    const active = () => Date.now() < deadline && !Atomics.load(cancelled, 0);
    async function check() {
        if (!active() || await gate.waitForCapacity(active) === false) throw Error('offline audit paused');
        if (os.freemem() < reserve) throw Error('insufficient memory reserve');
    }
    if (context.policy.id !== source.champion || context.ctx.id !== source.context) throw Error('wrong audit policy');
    parentPort.on('message', async draw => {
        try {
            await check();
            const result = collecting ? await positions.collect(context, draw, check)
                : await audit.evaluate(context, draw, source.collectionId, check);
            parentPort.postMessage({ index: draw.i, result });
        } catch (error) {
            parentPort.postMessage({ error });
        }
    });
}

async function run(count, requestedWorkers, replay = false, collecting = false) {
    const workers = workerCount(requestedWorkers);
    if (!Number.isInteger(count) || count < 1 || count > 1000) throw Error('invalid decision count');
    const schedule = Array.from({ length: 1000 }, (_, index) => positions.schedule(index));
    let source;
    if (collecting) {
        const { ctx, policy } = await load('run_0577');
        const collectionId = digest([ctx.id, policy.id, schedule, await hashFile(require.resolve('./strategic_positions'))]);
        source = { collectionId, champion: policy.id, context: ctx.id };
    } else source = await verified(positions.directory + '/report_1000.json');
    const modules = ['./strategic_audit', './strategic_features'];
    const auditId = collecting ? source.collectionId : digest([source, ...await Promise.all(modules.map(name => hashFile(require.resolve(name))))]);
    const original = collecting ? positions.directory : audit.directory;
    const directory = replay ? 'scratch/' + (collecting ? 'positions_' : 'audit_') + workers + '_' + count : original;
    const draws = schedule.slice(0, count);
    const started = Date.now();
    const cancelled = new Int32Array(new SharedArrayBuffer(4));
    const options = { workerData: { source, cancelled, collecting, deadline: started + 6900000 } };
    const pool = [];
    let computed = 0;
    try {
        const rows = await stage(directory, auditId, draws, async (draw, _check, lane) => {
            const worker = pool[lane] ??= new Worker(__filename, options);
            const reply = once(worker, 'message');
            worker.postMessage(draw);
            const [message] = await reply;
            if (message.error) throw message.error;
            if (message.index !== draw.i) throw Error('unexpected decision returned');
            computed++;
            return message.result;
        }, workers);
        if (collecting) {
            if (replay) {
                for (const row of rows) {
                    const saved = await verified(original + '/' + row.draw.i + '.json');
                    const stable = ({ id, draw, result }) => digest([id, draw, result.view, result.phase,
                        result.commands, result.record.detail, result.outcome]);
                    if (stable(row) !== stable(saved)) throw Error('position changed at ' + row.draw.i);
                }
            }
            const counts = Object.fromEntries(['opening', 'middle', 'late'].map(phase =>
                [phase, rows.filter(row => row.result.phase === phase).length]));
            await freeze(directory + '/report_' + count + '.json', { collectionId: source.collectionId, counts,
                count, champion: source.champion, context: source.context,
                searched: rows.filter(row => row.result.searches.length).length });
            console.log({ workers, count, computed, counts, replay, seconds: (Date.now() - started) / 1000 });
            return;
        }
        const invalid = {};
        for (const row of rows) {
            if (replay) {
                const saved = await verified(audit.directory + '/' + row.draw.i + '.json');
                if (digest(row) !== digest(saved)) throw Error('different decision at ' + row.draw.i);
            }
            const reason = row.result.invalid;
            if (reason) invalid[reason] = (invalid[reason] ?? 0) + 1;
        }
        const valid = rows.filter(row => !row.result.invalid).length;
        await freeze(directory + '/report_' + count + '.json', { auditId, source, count, valid, invalid });
        console.log({ workers, count, computed, valid, replay, seconds: (Date.now() - started) / 1000 });
    } finally {
        Atomics.store(cancelled, 0, 1);
        await Promise.all(pool.map(worker => worker.terminate()));
    }
}

if (require.main === module) {
    if (process.argv.slice(2).some(argument => argument.startsWith('--') && !['--replay', '--positions'].includes(argument)))
        throw Error('expected a decision count, optional worker count and optional --positions or --replay');
    const job = workerData ? serve(workerData) :
        run(Number(process.argv[2] ?? 1000), process.argv[3]?.startsWith('--') ? undefined : process.argv[3],
            process.argv.includes('--replay'), process.argv.includes('--positions'));
    job.catch(error => {
        if (workerData) parentPort.postMessage({ error });
        else console.error(error);
        process.exitCode = 1;
    });
}
module.exports = { workerCount, run };
