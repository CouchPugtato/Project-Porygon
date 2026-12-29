'use strict';

const os = require('node:os');
const {promisify} = require('node:util');
const {execFile} = require('node:child_process');
const {createResourceGate} = require('../tools/counterfactual_rollout');
const exec = promisify(execFile);

async function gpuReadings() {
    const {stdout} = await exec('nvidia-smi', ['--query-gpu=index,uuid,utilization.gpu,memory.free,memory.total',
        '--format=csv,noheader,nounits'], {windowsHide: true, timeout: 5000});
    return stdout.trim().split(/\r?\n/).map(line => {
        const [index, uuid, load, free, total] = line.split(/,\s*/);
        return {index: Number(index), uuid, load: Number(load), free: Number(free), total: Number(total)};
    });
}

function bounds(n, max, name) {
    if (!Number.isInteger(n) || n < 1 || n > max) throw new Error('invalid ' + name);
    return n;
}

// fixed device ownership for the lifetime of a seed
async function resources(options, readings = gpuReadings) {
    const devices = options.gpus ?? [];
    if (!Array.isArray(devices) || new Set(devices).size !== devices.length ||
        devices.some(n => !Number.isInteger(n) || n < 0)) throw new Error('invalid device list');
    const cpu = bounds(options.cpuPercent, 85, 'cpu limit');
    const memory = bounds(options.memoryPercent, 85, 'memory limit');
    const pauses = new Set();
    const gate = createResourceGate({maxSystemCpuPercent: cpu, maxSystemMemoryPercent: memory,
        resourceCheckSeconds: 1, launchStaggerMilliseconds: 100}, {log(message) {
            pauses.add('cpu or memory');
            console.log(message);
        }});
    const initial = devices.length ? await readings() : [];
    const slots = devices.map(index => {
        const device = initial.find(row => row.index === index);
        if (!device?.uuid?.startsWith('GPU-')) throw new Error('missing gpu ' + index);
        return device.uuid;
    });
    const busy = bounds(options.gpuPercent, 95, 'gpu limit');
    let sample, next = 0;
    async function available(uuid) {
        if (!uuid) return true;
        if (performance.now() >= next) {
            next = performance.now() + 2000;
            sample = readings();
        }
        const gpu = (await sample).find(row => row.uuid === uuid);
        if (!gpu || ![gpu.load,gpu.free,gpu.total].every(Number.isFinite) || gpu.total <= 0)
            throw new Error('missing gpu telemetry');
        const ready = gpu.load < busy && gpu.free >= 1024 && gpu.free / gpu.total >= 0.2;
        if (!ready) {
            if (!pauses.has(uuid)) console.log('[resident] waiting for gpu', gpu.index, gpu.load + '%', gpu.free, 'MiB free');
            pauses.add(uuid);
        }
        return ready;
    }
    const reserve = options.reserveGiB ? bounds(options.reserveGiB, 128, 'memory reserve') * 1024 ** 3 : 0;
    if (reserve >= os.totalmem()) throw Error('memory reserve exceeds installed memory');
    return {slots, gate, available, pauses, reserve};
}

function utilization() {
    let idle = 0, total = 0;
    for (const { times } of os.cpus()) {
        idle += times.idle;
        total += Object.values(times).reduce((sum, value) => sum + value, 0);
    }
    return { idle, total, memory: 100 * (1 - os.freemem() / os.totalmem()) };
}

function adaptiveWidth(maximum, options, read = utilization) {
    let width = Math.min(maximum, bounds(options.initialWorkers, 12, 'initial workers'));
    let previous = read(), started = performance.now(), completed = 0, priorRate = 0, priorWidth = width;
    let ceiling = maximum;
    return {
        get width() { return width; },
        finish(units, slow = false, now = performance.now()) {
            completed += units;
            if (!slow && now - started < 8000) return;
            const current = read();
            const cpu = 100 * (1 - (current.idle - previous.idle) / Math.max(1, current.total - previous.total));
            const rate = completed * 1000 / Math.max(1, now - started);
            const before = width;
            if (slow || cpu >= options.cpuPercent - 5 || current.memory >= options.memoryPercent - 3) {
                width = Math.max(1, width - 2);
                if (slow) ceiling = width;
            } else if (completed >= width) {
                if (priorRate && priorWidth < width && rate < priorRate * 1.03) {
                    width = ceiling = priorWidth;
                } else if (cpu < options.cpuPercent - 10) width = Math.min(ceiling, width + 1);
            } else return;
            priorRate = rate;
            priorWidth = before;
            previous = current;
            started = now;
            completed = 0;
            if (before !== width) console.log('[capacity]', before, 'to', width, 'workers', cpu.toFixed(1) + '% cpu');
        }
    };
}

async function parallel(jobs, width, limits, deadline, work) {
    bounds(width, 20, 'worker count');
    const results = new Array(jobs.length);
    let cursor = 0, failure, nextLaunch = 0;
    const active = () => !failure && Date.now() < deadline;
    async function lane(i) {
        let started = false;
        const uuid = limits.slots[i];
        const check = async (launch = false) => {
            const start = performance.now();
            while (active()) {
                if (await limits.gate.waitForCapacity(active) === false) break;
                if ((!limits.reserve || os.freemem() >= limits.reserve) && await limits.available(uuid)) {
                    if (launch) {
                        const at = Math.max(performance.now(), nextLaunch);
                        nextLaunch = at + 100;
                        await new Promise(done => setTimeout(done, Math.max(0, at - performance.now())));
                    }
                    if (active()) return (performance.now() - start) / 1000;
                    break;
                }
                await new Promise(resolve => setTimeout(resolve, 1000));
            }
            throw failure ?? new Error('experiment deadline reached');
        };
        try {
            while (!failure && cursor < jobs.length) {
                if (limits.adaptive && i >= limits.adaptive.width) {
                    if (!active()) throw Error('experiment deadline reached');
                    await new Promise(resolve => setTimeout(resolve, 100));
                    continue;
                }
                const index = cursor++;
                const wait = await check(!limits.adaptive || !started);
                started = true;
                results[index] = await work(jobs[index], {uuid, check, wait, index, slot: i});
                if (limits.adaptive) {
                    const rows = results[index];
                    const slow = rows.some(row => [row.records, row.control].some(records => records?.some(record =>
                        [record.reason, record.review?.reason].some(reason => reason?.includes('deadline')))));
                    limits.adaptive.finish(rows.length, slow);
                }
            }
        } catch (error) {
            failure ??= error;
        }
    }
    const count = Math.min(width, jobs.length, limits.slots.length || width);
    await Promise.all(Array.from({length: count}, (_, i) => lane(i)));
    if (failure) throw failure;
    return results;
}

// durations overlap across workers so throughput uses elapsed wall time
function profile(rows, seconds) {
    const sum = key => rows.reduce((n, row) => n + (row[key] ?? 0), 0);
    const decisions = sum('decisions');
    return {seconds, decisions, games: sum('games'), decisions_per_second: seconds ? decisions / seconds : 0,
        worker_seconds: Object.fromEntries(['collection','inference','update','storage','wait','gpu'].map(k => [k,sum(k)]))};
}

module.exports = {resources, bounds, parallel, profile, utilization, adaptiveWidth, gpuReadings};
