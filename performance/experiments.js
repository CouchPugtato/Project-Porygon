'use strict';

const path = require('node:path');
const os = require('node:os');
const fs = require('node:fs/promises');
const { Worker } = require('node:worker_threads');
const { setTimeout: delay } = require('node:timers/promises');
const { acquireRunLock, writeJsonAtomic } = require('../tools/counterfactual_rollout');
const { digest, read, identity, publish } = require('../tools/entity_trial');
const { resume } = require('../tools/entity_scale');
const { hashFile } = require('../tools/tactical_teacher_smoke');
const { freeze } = require('./matched_scale');
const { battleWorker } = require('./review_match');
const { resources, bounds, adaptiveWidth } = require('./scheduler');
const { monitor, pressure, statistics } = require('./telemetry');

const limits = require('./throughput.json');
const runtime = path.resolve('build-local/throughput/resident.exe');
const root = path.resolve('models/diagnostics/experiments');
const trainingBatchesPerGame = 8;

function queue(config, devices = []) {
    if (typeof config.run !== 'string' || !/^[a-z0-9_]{1,64}$/.test(config.run)) throw Error('invalid run');
    bounds(config.seconds, 7200, 'seconds');
    bounds(config.maxWorkers, 20, 'worker count');
    if (!Array.isArray(config.jobs)) throw Error('missing jobs');
    bounds(config.jobs.length, 32, 'job count');
    const seeds = new Set();
    const tasks = [];
    for (const [job, spec] of config.jobs.entries()) {
        const { kind, priority, seed, opponent } = spec;
        bounds(priority, 10, 'priority');
        bounds(seed, 1000000000, 'seed');
        const training = kind === 'train';
        if (training) bounds(spec.decisions, 500000, 'decisions');
        else if (!['evaluate', 'collect'].includes(kind) || !['random', 'champion'].includes(opponent) ||
            spec.games % 2) throw Error('invalid battle job or unpaired games');
        const count = training ? bounds(spec.seeds, 32, 'training seeds') : bounds(spec.games, 4000, 'games');
        for (let index = 0; index < count; index++) {
            const taskSeed = training ? seed + index * 1000000 : seed;
            if (training || !index) {
                if (seeds.has(taskSeed)) throw Error('duplicate experiment seed');
                seeds.add(taskSeed);
            }
            const device = training && index < devices.length ? devices[index] : null;
            tasks.push({ key: job + '_' + index, job, index, kind, priority, seed: taskSeed, opponent,
                decisions: spec.decisions, device });
        }
    }
    return tasks;
}

function select(pending, active, blocked) {
    const considered = new Set();
    let best, highest = 0;
    for (const task of pending) {
        if (considered.has(task.job) || task.device && (blocked.has(task.device) ||
            active.some(current => current.device === task.device))) continue;
        const assigned = active.filter(current => current.job === task.job).length;
        const score = task.priority / (1 + assigned) + (assigned ? 0 : 10);
        considered.add(task.job);
        if (score > highest) {
            best = task;
            highest = score;
        }
    }
    return best;
}

async function manifest(config, devices) {
    const { hashes } = await identity();
    const training = { ...require('./trial.json'), batch: 2, snapshotBatches: 4, seedWorkers: 1 };
    const source = await read(training.source);
    if (source.parents.map(parent => parent.seed).join() !== '46401,46402,46403') throw Error('unexpected parents');
    for (const parent of source.parents) await verify(parent);
    for (const file of [runtime, 'build-local/throughput/system_usage.exe', 'build-local/live-expanded/resident.exe', 'performance/decoder.ptx',
        'tools/entity_scale.js', 'tools/entity_teams.js', ...['experiments', 'experiment_worker', 'run', 'resident',
            'scheduler', 'telemetry', 'throughput', 'champions', 'offline_search', 'live_search', 'decision_audit',
            'review_match', 'strategic_search', 'depth_review', 'weighted_worlds', 'weighted_search',
            'strategic_check', 'endgame_matrix', 'curve_live', 'expanded_actions', 'interventions', 'reply_mix'].map(name => require.resolve('./' + name))])
        hashes[path.relative('.', file)] = await hashFile(file);
    return { config, limits, devices, hashes, training, source: digest(source), fixedWork: true, promotion: false };
}

async function verify(model) {
    if (await hashFile(model.checkpoint) !== model.sha256) throw Error('changed checkpoint ' + model.checkpoint);
}

async function restore(tasks, directory, planId) {
    const completed = new Map();
    for (const task of tasks) {
        task.id = digest([planId, task.key]);
        task.file = path.join(directory, task.key + '.json');
        const state = await resume(task.file, task.id, {});
        if (!state.result) continue;
        if (typeof state.result.fingerprint !== 'string' || !Number.isFinite(state.seconds) ||
            !Number.isInteger(state.result.decisions) || state.result.decisions < 1)
            throw Error('invalid saved task ' + task.key);
        if (task.kind === 'train') await verify(state.result.model);
        completed.set(task.key, state);
    }
    return completed;
}

function report(config, tasks, completed, samples, restored, seconds) {
    const finished = tasks.filter(task => completed.has(task.key));
    const jobs = config.jobs.map((job, index) => {
        const results = finished.filter(task => task.job === index).map(task => completed.get(task.key));
        const sum = key => results.reduce((total, row) => total + row.result[key], 0);
        const elapsed = results.reduce((total, row) => total + row.seconds, 0);
        return { ...job, completed: results.length, decisionsProcessed: sum('decisions'), gamesPlayed: sum('games'),
            decisionsPerWorkerSecond: elapsed ? sum('decisions') / elapsed : null,
            score: ['evaluate', 'collect'].includes(job.kind) && results.length ? sum('score') / results.length : null,
            fingerprint: digest(results.map(row => row.result.fingerprint)),
            usageWhileActive: statistics(samples.filter(sample => sample.jobs.includes(index))) };
    });
    return { status: finished.length === tasks.length ? 'complete' : 'paused', restored, total: tasks.length,
        completed: finished.length, jobs, seconds, sessionUsage: statistics(samples),
        tasksPerMinute: seconds ? 60 * (finished.length - restored) / seconds : null, promotion: false };
}

async function dispatch(plan, directory, tasks, completed, capacity, limit, workerFile = require.resolve('./experiment_worker')) {
    const { config, training } = plan;
    const restored = completed.size;
    const pending = tasks.filter(task => !completed.has(task.key));
    const started = Date.now();
    const deadline = started + config.seconds * 1000;
    const signal = new Int32Array(new SharedArrayBuffer(4));
    const samples = [];
    const workers = [];
    const running = new Map();
    const usageLog = path.join(directory, 'usage_' + started + '.jsonl');
    const controller = adaptiveWidth(config.maxWorkers, limits);
    const meter = monitor();
    let nextSample = 0, allowance = 0, peakWorkers = 0, blocked = new Set();
    const stop = () => { limit = completed.size - restored + running.size; };
    process.once('SIGINT', stop);
    try {
        await meter.sample();
        await delay(1000);
        while (running.size || pending.length && completed.size - restored < limit) {
            if (Date.now() >= deadline) throw Error('experiment deadline reached');
            if (Date.now() >= nextSample) {
                const usage = await meter.sample();
                const reason = pressure(usage, limits);
                if (reason === 'unavailable') throw Error('missing system usage');
                const pause = reason === 'memory' ? 1 : reason === 'cpu' ? 2 : 0;
                Atomics.store(signal, 0, pause);
                blocked = new Set();
                for (const device of capacity.slots) if (!await capacity.available(device)) blocked.add(device);
                const active = running.size;
                const jobs = [...new Set([...running.values()].map(entry => entry.task.job))];
                const sample = { time: Date.now(), usage, active, jobs, reason, width: controller.width, completed: completed.size };
                samples.push(sample);
                await fs.appendFile(usageLog, JSON.stringify(sample) + '\n');
                const headroom = Math.min(usage.freeGiB - limits.reserveGiB,
                    (limits.memoryPercent - usage.memory) * os.totalmem() / (100 * 1024 ** 3));
                allowance = pause ? 0 : Math.min(controller.width, active + Math.floor(headroom));
                nextSample = sample.time + 1000;
            }
            while (pending.length && running.size < allowance && completed.size - restored + running.size < limit) {
                const task = select(pending, [...running.values()].map(entry => entry.task), blocked);
                if (!task) break;
                pending.splice(pending.indexOf(task), 1);
                let worker = workers.find(candidate => !running.has(candidate));
                if (!worker) {
                    const thread = new Worker(workerFile,
                        { workerData: { directory, runtime, deadline, signal, training } });
                    thread.on('message', message => {
                        if (message === 'saved') controller.finish(1 / trainingBatchesPerGame);
                    });
                    worker = battleWorker(thread, workers.length, deadline);
                    workers.push(worker);
                }
                const launched = Date.now();
                const done = worker.play(task).then(result => ({ worker, result }), error => ({ worker, error }));
                running.set(worker, { done, task, launched });
                peakWorkers = Math.max(peakWorkers, running.size);
            }
            const event = await Promise.race([delay(Math.max(1, nextSample - Date.now())),
                ...[...running.values()].map(entry => entry.done)]);
            if (!event) continue;
            if (event.error) throw event.error;
            if (!event.result) throw Error('experiment worker timed out');
            const { task, launched } = running.get(event.worker);
            running.delete(event.worker);
            const state = { id: task.id, seconds: (Date.now() - launched) / 1000, result: event.result };
            await publish(task.file, state);
            completed.set(task.key, state);
            if (task.kind !== 'train') controller.finish(1);
            const elapsed = (Date.now() - started) / 1000;
            const eta = elapsed * (tasks.length - completed.size) / (completed.size - restored);
            console.log('[experiments]', task.kind, completed.size + '/' + tasks.length,
                'elapsed=' + elapsed.toFixed(1) + 's', 'eta=' + Math.ceil(eta) + 's');
        }
    } finally {
        process.removeListener('SIGINT', stop);
        Atomics.store(signal, 0, -1);
        meter.close();
        await Promise.all(workers.map(worker => worker.close()));
        const summary = report(config, tasks, completed, samples, restored, (Date.now() - started) / 1000);
        await writeJsonAtomic(path.join(directory, 'report.json'), { ...summary, peakWorkers });
    }
}

async function main(file, limit = Infinity) {
    const config = await read(file ?? path.join(__dirname, 'experiments.json'));
    const capacity = await resources(limits);
    const tasks = queue(config, capacity.slots);
    const directory = path.join(root, config.run);
    await fs.mkdir(directory, { recursive: true });
    const lock = await acquireRunLock(root);
    try {
        const plan = await manifest(config, capacity.slots);
        await freeze(path.join(directory, 'plan.json'), plan);
        const completed = await restore(tasks, directory, digest(plan));
        console.log('[experiments]', config.run, 'restored=' + completed.size + '/' + tasks.length);
        if (completed.size !== tasks.length) {
            await dispatch(plan, directory, tasks, completed, capacity, limit);
        } else {
            const summaryFile = path.join(directory, 'report.json');
            const saved = await read(summaryFile);
            if (saved?.status !== 'complete')
                await writeJsonAtomic(summaryFile, report(config, tasks, completed, [], completed.size, 0));
        }
        console.log('[experiments]', path.join(directory, 'report.json'));
    } finally {
        await lock.release();
    }
}

if (require.main === module) {
    const args = process.argv.slice(2);
    const index = args.indexOf('--limit');
    const limit = index < 0 ? Infinity : bounds(Number(args.splice(index, 2)[1]), 128000, 'task limit');
    if (args.length > 1) throw Error('expected one experiment config');
    main(args[0], limit).catch(error => { console.error(error); process.exitCode = 1; });
}

module.exports = { queue, select, restore, report, main, dispatch, manifest };
