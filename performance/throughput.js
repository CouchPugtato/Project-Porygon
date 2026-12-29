'use strict';

const os = require('node:os');
const { Worker, parentPort, workerData } = require('node:worker_threads');
const { load, player, begin, reference } = require('./champions');
const { verified } = require('./native');
const { resources, bounds, utilization: sample } = require('./scheduler');
const { digest } = require('../tools/entity_trial');

function decisions(records) {
    return records.map(record => [record.turn, record.choice, record.rollouts, record.review?.played,
        record.review?.reason, record.review?.choice, record.review?.branches]);
}

function fingerprint(score, candidate, opponent = []) {
    function trace(records) {
        return [decisions(records), records.map(record => [record.reason, record.detail?.played])];
    }
    return digest([score, trace(candidate), trace(opponent)]);
}

async function replay({ draws, cursor, deadline, fixedWork }) {
    const context = await load('run_0591');
    const opponent = draws[0].opponent === 'champion'
        ? { ctx: context.ctx, policy: await reference(context.ctx, 'run_0577') } : null;
    const { gate, reserve } = await resources(require('./throughput.json'));
    const active = () => Date.now() < deadline && !Atomics.load(cursor, 1);
    async function check() {
        if (!active() || await gate.waitForCapacity(active) === false) throw Error('replay interrupted');
    }
    let agent, control;
    try {
        while (active()) {
            const index = Atomics.add(cursor, 0, 1);
            if (index >= draws.length) return;
            const draw = draws[index];
            await check();
            if (os.freemem() < reserve) throw Error('memory reserve exhausted');
            const started = performance.now();
            if (!agent) agent = await player(context, draw.lane, draw.search, check, fixedWork);
            else begin(agent.config, context.policy, draw.search);
            if (opponent) {
                if (!control) control = await player(opponent, draw.lane, draw.search, check, fixedWork);
                else begin(control.config, opponent.policy, draw.search);
            }
            const ready = performance.now();
            const game = await (draw.reverse ? control : agent).game(0, null, 'native', draw.seed, draw.index,
                opponent ? 'historical' : 'random', draw.reverse ? agent : control);
            const records = agent.records.concat(control?.records ?? []);
            const score = (1 + game.result.reward * (draw.reverse ? -1 : 1)) / 2;
            const match = score === draw.score && digest(decisions(agent.records)) === digest(decisions(draw.records)) &&
                (!control || digest(decisions(control.records)) === digest(decisions(draw.control)));
            parentPort.postMessage({ index, match, fingerprint: fingerprint(score, agent.records, control?.records),
                setup: ready - started, play: performance.now() - ready,
                decisions: records.length, inference: game.inference * 1000,
                deadlines: records.filter(record => [record.reason, record.review?.reason].some(reason => reason?.includes('deadline'))).length });
        }
        throw Error('replay budget exhausted');
    } finally {
        await Promise.all([agent?.close(), control?.close()]);
    }
}

async function measure(draws, workers, fixedWork = false) {
    const cursor = new Int32Array(new SharedArrayBuffer(8));
    const started = performance.now();
    const before = sample();
    let peakMemory = before.memory;
    const timer = setInterval(() => { peakMemory = Math.max(peakMemory, sample().memory); }, 500);
    const rows = [];
    const deadline = Date.now() + 600000;
    try {
        const tasks = Array.from({ length: workers }, () => new Promise((resolve, reject) => {
            const worker = new Worker(__filename, { workerData: { draws, cursor, deadline, fixedWork } });
            worker.on('message', row => rows.push(row));
            worker.once('error', reject);
            worker.once('exit', code => code ? reject(Error('worker failed')) : resolve());
        }).catch(error => { Atomics.store(cursor, 1, 1); throw error; }));
        const results = await Promise.allSettled(tasks);
        for (const result of results) if (result.status === 'rejected') throw result.reason;
    } finally {
        clearInterval(timer);
    }
    if (rows.length !== draws.length || new Set(rows.map(row => row.index)).size !== draws.length)
        throw Error('incomplete benchmark');
    const after = sample();
    const seconds = (performance.now() - started) / 1000;
    const sum = key => rows.reduce((total, row) => total + row[key], 0);
    const fingerprint = digest(rows.sort((first, second) => first.index - second.index).map(row => row.fingerprint));
    return { workers, fixedWork, fingerprint, games: rows.length, seconds, gamesPerMinute: 60 * rows.length / seconds,
        cpuPercent: 100 * (1 - (after.idle - before.idle) / (after.total - before.total)), peakMemory,
        decisions: sum('decisions'), setupMs: sum('setup'), playMs: sum('play'), inferenceMs: sum('inference'),
        mismatches: rows.filter(row => !row.match).map(row => row.index).sort((left, right) => left - right),
        deadlines: sum('deadlines') };
}

async function sweep(count, widths, duel, fixedWork) {
    const stage = duel ? '0_screen_champion' : '0_field_random';
    const draws = [];
    for (let block = 0; draws.length < count; block++) {
        const file = 'models/diagnostics/run_0591_breadth_review/' + stage + '/' + block + '_0.json';
        draws.push(...(await verified(file)).games);
    }
    if (draws.some(draw => draw.lane !== 0 || draw.opponent !== (duel ? 'champion' : 'random') || (!duel && draw.reverse))) throw Error('incompatible replay');
    let baseline;
    for (const width of widths) {
        const report = await measure(draws.slice(0, count), bounds(width, Math.min(count, 20), 'workers'), fixedWork);
        console.log(JSON.stringify({ stage, ...report }));
        baseline ??= report.fingerprint;
        if (fixedWork && (report.deadlines || report.fingerprint !== baseline)) throw Error('inconsistent fixed work replay');
    }
}

if (require.main === module) {
    const duel = process.argv.includes('--duel');
    const widths = process.argv.slice(3).filter(argument => !['--duel', '--fixed'].includes(argument)).map(Number);
    const job = workerData ? replay(workerData) : sweep(bounds(Number(process.argv[2] ?? 24), 64, 'games'),
        widths.length ? widths : duel ? [2, 4] : [2, 4, 6, 8, 12, 16, 20], duel, process.argv.includes('--fixed'));
    job.catch(error => { throw error; });
}
module.exports = { sample, decisions, fingerprint, measure };
