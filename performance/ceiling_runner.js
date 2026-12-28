'use strict';

const os = require('node:os');
const { access } = require('node:fs/promises');
const { setTimeout: delay } = require('node:timers/promises');
const { once } = require('node:events');
const { Worker, workerData, parentPort } = require('node:worker_threads');
const { resources } = require('./scheduler');
const { stage } = require('./opponent_games');
const { load } = require('./champions');
const { freeze } = require('./matched_scale');
const { workerCount } = require('./parallel_audit');
const { hashFile } = require('../tools/tactical_teacher_smoke');
const { digest } = require('../tools/entity_trial');
const positions = require('./ceiling_positions');
const audit = require('./ceiling_audit');

async function serve({ source, cancelled, deadline }) {
    const context = await load('run_0591');
    if (await positions.identity(context) !== source) throw Error('different diagnostic source');
    const { gate } = await resources(require('./trial.json'));
    const active = () => !Atomics.load(cancelled, 0) && Date.now() < deadline;
    async function check() {
        if (!active() || await gate.waitForCapacity(active) === false || os.freemem() < 4 * 1024 ** 3)
            throw Error('diagnostic paused');
    }
    parentPort.on('message', async draw => {
        try {
            const result = await audit.evaluate(context, draw, source, check);
            parentPort.postMessage({ index: draw.i, result });
        } catch (error) { parentPort.postMessage({ error }); }
    });
}

async function identity(source) {
    const files = ['./ceiling_state', './ceiling_audit', './strategic_audit', './rollout_pair', './observed_board'];
    return digest([source, ...await Promise.all(files.map(name => hashFile(require.resolve(name))))]);
}

async function run(count, workers) {
    if (!Number.isInteger(count) || count < 1 || count > positions.draws.length) throw Error('invalid diagnostic count');
    const source = await positions.identity(await load('run_0591'));
    const auditId = await identity(source);
    const pool = [];
    const cancelled = new Int32Array(new SharedArrayBuffer(4));
    const deadline = Date.now() + 6900000;
    try {
        const rows = await stage(audit.directory, auditId, positions.draws.slice(0, count), async (draw, check, lane) => {
            for (;;) {
                await check();
                try {
                    await access(positions.directory + '/' + draw.i + '.json');
                    break;
                } catch (error) {
                    if (error.code !== 'ENOENT') throw error;
                    await delay(3000);
                }
            }
            const worker = pool[lane] ??= new Worker(__filename, { workerData: { source, deadline, cancelled } });
            const pending = once(worker, 'message');
            worker.postMessage(draw);
            const [reply] = await pending;
            if (reply.error) throw reply.error;
            if (reply.index !== draw.i || reply.result.scope !== positions.scope || reply.result.trainingEligible !== false)
                throw Error('unexpected diagnostic result');
            return reply.result;
        }, workerCount(workers));
        const report = { source, auditId, count, scope: positions.scope, trainingEligible: false,
            valid: rows.filter(row => !row.result.invalid).length };
        await freeze(audit.directory + '/report_' + count + '.json', report);
        console.log(report);
    } finally {
        Atomics.store(cancelled, 0, 1);
        await Promise.all(pool.map(worker => worker.terminate()));
    }
}

if (require.main === module) (workerData ? serve(workerData) : run(Number(process.argv[2]), process.argv[3])).catch(error => {
    if (workerData) parentPort.postMessage({ error });
    else console.error(error);
    process.exitCode = 1;
});
module.exports = { identity, run };
