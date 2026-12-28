'use strict';

const fs = require('node:fs/promises');
const os = require('node:os');
const { Worker, workerData } = require('node:worker_threads');
const { load, player, reference } = require('./champions');
const { schedule, evaluate } = require('./decision_suite');
const { resources } = require('./scheduler');
const { battleCapacity, interruption } = require('./intervention_trial');
const { verified } = require('./native');
const { freeze } = require('./matched_scale');
const { digest } = require('../tools/entity_trial');
const { hashFile } = require('../tools/tactical_teacher_smoke');
const { acquireRunLock } = require('../tools/counterfactual_rollout');

const directory = 'models/diagnostics/run_0594_value_duel';
const seed = 1200000000;
const draws = schedule('confirm', 'champion', 0, seed);
const path = index => directory + '/' + index + '.json';

async function setup() {
    const learned = await load('run_0592');
    const baseline = { ctx: learned.ctx, policy: await reference(learned.ctx, 'run_0591') };
    const plan = { learned: learned.policy.id, baseline: baseline.policy.id, context: learned.ctx.id,
        seed, schedule: digest(draws), source: await hashFile(__filename) };
    return { learned, baseline, plan };
}

async function play(learned, baseline, draw, check) {
    const candidate = await player(learned, draw.lane, draw.search, check);
    let control;
    try {
        control = await player(baseline, draw.lane, draw.search, check);
        const [first, second] = draw.reverse ? [control, candidate] : [candidate, control];
        const game = await first.game(0, null, 'native', draw.seed, draw.index, 'historical', second);
        const score = (1 + game.result.reward * (draw.reverse ? -1 : 1)) / 2;
        const times = agent => agent.records.map(record => record.ms);
        return { ...draw, score, confirmed: game.choice_rejections.length,
            candidateMs: times(candidate), controlMs: times(control) };
    } finally {
        await Promise.all([candidate.close(), control?.close()]);
    }
}

async function work({ start, stop, worker, deadline, cancelled }) {
    const { learned, baseline, plan } = await setup();
    const identity = digest(plan);
    const { gate } = await resources(require('./trial.json'));
    const started = Date.now();
    let completed = 0;
    const active = () => Date.now() < deadline && !Atomics.load(cancelled, 0);
    const check = async () => {
        if (!active()) throw Error('comparison paused');
        await battleCapacity(gate, deadline);
        if (os.freemem() < 4 * 1024 ** 3) throw Error('insufficient free memory');
    };
    for (let index = start + worker; index < stop; index += 2) {
        const file = path(index);
        if (await fs.stat(file).catch(error => { if (error.code !== 'ENOENT') throw error; })) {
            if ((await verified(file)).identity !== identity) throw Error('unexpected saved policy');
            continue;
        }
        for (;;) {
            if (!active() || await gate.waitForCapacity(active) === false) throw Error('comparison paused');
            try {
                await check();
                await freeze(file, { identity, index, game: await play(learned, baseline, draws[index], check) });
                break;
            } catch (error) {
                if (!error.message.includes(interruption)) throw error;
            }
        }
        completed++;
        if (completed % 48 === 0) {
            const elapsed = (Date.now() - started) / 1000;
            const remaining = Math.floor((stop - index - 1) / 2);
            console.log('worker', worker, 'remaining', remaining, 'elapsed', Math.round(elapsed) + 's',
                'eta', Math.round(remaining * elapsed / completed) + 's');
        }
    }
}

async function summarize(plan) {
    const games = [];
    const identity = digest(plan);
    for (const [index, draw] of draws.entries()) {
        const saved = await verified(path(index));
        if (saved.identity !== identity || saved.index !== index ||
            Object.keys(draw).some(key => draw[key] !== saved.game[key])) throw Error('unmatched comparison');
        games.push(saved.game);
    }
    const result = evaluate(games, 'confirm', 'champion', 0, seed);
    const latency = key => {
        const times = games.flatMap(game => game[key]).sort((left, right) => left - right);
        if (!times.length || !times.every(Number.isFinite)) throw Error('invalid timing');
        return times[Math.floor(0.95 * times.length)];
    };
    const candidateMs = latency('candidateMs');
    const controlMs = latency('controlMs');
    const promoted = result.clearedDirect && candidateMs < 1500 && controlMs < 1500 ? 'run_0592' : 'run_0591';
    const report = { plan, result, candidateMs, controlMs, promoted };
    await freeze(directory + '/report.json', report);
    return report;
}

async function main(part) {
    if (![1, 2].includes(part)) throw Error('expected part 1 or 2');
    await fs.mkdir(directory, { recursive: true });
    const lock = await acquireRunLock(directory);
    try {
        const { plan } = await setup();
        await freeze(directory + '/plan.json', plan);
        const cancelled = new Int32Array(new SharedArrayBuffer(4));
        const deadline = Date.now() + 6900000;
        const start = (part - 1) * 1200;
        const jobs = [0, 1].map(worker => new Promise((resolve, reject) => {
            const task = new Worker(__filename, { workerData: { start, stop: start + 1200, worker, deadline, cancelled } });
            task.once('error', reject);
            task.once('exit', code => code ? reject(Error('comparison worker stopped')) : resolve());
        }).catch(error => { Atomics.store(cancelled, 0, 1); throw error; }));
        for (const result of await Promise.allSettled(jobs)) if (result.status === 'rejected') throw result.reason;
        if (part === 2) console.log(await summarize(plan));
        else console.log('first half complete');
    } finally { await lock.release(); }
}

if (require.main === module) (workerData ? work(workerData) : main(Number(process.argv[2]))).catch(error => {
    console.error(error.stack.slice(0, 1100));
    process.exitCode = 1;
});
module.exports = { summarize, directory, setup };
