'use strict';

const { spawn } = require('node:child_process');
const { createInterface } = require('node:readline');
const { gpuReadings } = require('./scheduler');

function monitor() {
    const child = spawn('build-local/throughput/system_usage.exe', [], { windowsHide: true });
    const lines = createInterface({ input: child.stdout });
    let failure;
    child.on('error', error => { failure = error; });
    child.stdin.on('error', error => { failure = error; });

    async function sample() {
        if (failure || child.exitCode !== null) throw failure ?? Error('usage monitor exited');
        const reading = new Promise((resolve, reject) => {
            const timeout = setTimeout(() => reject(failure ?? Error('usage monitor stalled')), 5000);
            lines.once('line', line => {
                clearTimeout(timeout);
                resolve(line);
            });
            child.stdin.write('s');
        });
        const [line, devices] = await Promise.all([reading, gpuReadings().catch(() => null)]);
        const usage = JSON.parse(line);
        for (const name of Object.keys(usage)) if (usage[name] < 0) usage[name] = null;
        for (const device of devices ?? []) {
            usage['gpu' + device.index] = Number.isFinite(device.load) ? device.load : null;
            usage['vramMiB' + device.index] = device.total - device.free;
        }
        return { ...usage, gpuAvailable: Boolean(devices?.length) };
    }
    return { sample, close() { lines.close(); child.stdin.end(); child.kill(); } };
}

function statistics(samples) {
    const metrics = {};
    for (const { usage } of samples) {
        for (const [name, value] of Object.entries(usage)) {
            if (!Number.isFinite(value)) continue;
            const metric = metrics[name] ??= { count: 0, mean: 0, min: value, peak: value };
            metric.mean += (value - metric.mean) / ++metric.count;
            metric.min = Math.min(metric.min, value);
            metric.peak = Math.max(metric.peak, value);
        }
    }
    return metrics;
}

function pressure(usage, limits) {
    if (![usage.cpu, usage.memory, usage.freeGiB].every(Number.isFinite)) return 'unavailable';
    if (usage.memory >= limits.memoryPercent || usage.freeGiB <= limits.reserveGiB) return 'memory';
    if (usage.cpu >= limits.cpuPercent) return 'cpu';
    if (limits.gpus.some(index => !Number.isFinite(usage['gpu' + index]) ||
        usage['gpu' + index] >= limits.gpuPercent)) return 'gpu';
    return null;
}

module.exports = { monitor, statistics, pressure };
