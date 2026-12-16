'use strict';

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
    return {slots, gate, available, pauses};
}

async function parallel(jobs, width, limits, deadline, work) {
    bounds(width, 8, 'worker count');
    const results = new Array(jobs.length);
    let cursor = 0, failure, nextLaunch = 0;
    const active = () => !failure && Date.now() < deadline;
    async function lane(i) {
        const uuid = limits.slots[i];
        const check = async (launch = false) => {
            const start = performance.now();
            while (active()) {
                if (await limits.gate.waitForCapacity(active) === false) break;
                if (await limits.available(uuid)) {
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
                const index = cursor++;
                const wait = await check(true);
                results[index] = await work(jobs[index], {uuid, check, wait, index});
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

module.exports = {resources, bounds, parallel, profile};
