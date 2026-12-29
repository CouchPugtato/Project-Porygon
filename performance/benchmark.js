'use strict';

const fs = require('node:fs/promises');
const path = require('node:path');
const os = require('node:os');
const {train: reference} = require('../tools/entity_scale');
const {read, digest} = require('../tools/entity_trial');
const {parallel, resources, bounds, profile, utilization} = require('./scheduler');
const {train, validate} = require('./run');

async function benchmark(decisions, gpus) {
    const defaults = await read(path.join(__dirname,'trial.json'));
    const {parents, teams} = await read(defaults.source);
    const native = path.resolve('build-local/throughput', path.basename(require('./resident').executable));
    const optimized = await fs.stat(native).then(() => true, error => {
        if (error.code !== 'ENOENT') throw error;
        return false;
    });
    const deadline = Date.now() + 600000;
    const dir = await fs.mkdtemp(path.join(os.tmpdir(),'porygon-bench-'));
    const reports = [];
    try {
        async function run(label, workers, batch, backend, options, devices = gpus) {
            const config = {...defaults, decisions, batch, backend, seedWorkers: workers,
                gpus: backend === 'cpu' ? [] : devices};
            validate(config);
            const limits = await resources(config);
            const folder = path.join(dir, label);
            await fs.mkdir(folder);
            const file = name => path.join(folder, name);
            const id = digest(config);
            const samples = [];
            const before = utilization();
            const started = performance.now();
            const models = await parallel(parents, workers, limits, deadline, async (parent,lane) => {
                if (label === 'reference') {
                    const goal = parent.decisions + decisions;
                    const state = await reference({teams, id, file, check: lane.check,
                        training: {seed_offset: config.trainingSeed + lane.index * 1000000 - parent.seed * 10000,
                            tactical: config.tacticalPercent}, milestones: [parent.decisions, goal]}, parent, goal);
                    return state.sha256;
                }
                const state = await train({teams, id, config, file, options}, parent, lane);
                samples.push(...state.rows);
                return state.model.sha256;
            });
            const seconds = (performance.now() - started) / 1000;
            const files = await fs.readdir(folder);
            const sizes = await Promise.all(files.map(async name => (await fs.stat(file(name))).size));
            const bytes = sizes.reduce((total, size) => total + size, 0);
            const rate = decisions * parents.length / seconds;
            const after = utilization();
            const cpuPercent = 100 * (1 - (after.idle - before.idle) / Math.max(1, after.total - before.total));
            const report = {label, seconds, rate, bytes, models, cpuPercent, memoryPercent: after.memory,
                stages: profile(samples, seconds).worker_seconds, pauses: [...limits.pauses]};
            if (['optimized', 'three_seeds'].includes(label) && digest(models) !== digest(reports.find(row => row.label === 'batched').models))
                throw Error('optimized training changed checkpoints');
            if (label === 'resident' && digest(models) !== digest(reports[0].models))
                throw Error('resident checkpoint mismatch');
            reports.push(report);
            console.log(JSON.stringify(report));
            console.log(label, seconds.toFixed(2) + 's', rate.toFixed(2), 'decisions per second',
                (bytes / 1048576).toFixed(1), 'MiB retained', report.pauses.length ? 'resource limited' : 'unpaused');
        }
        await run('reference', 1, 1, 'cpu');
        await run('resident', 2, 1, 'cpu');
        await run('batched', 2, 2, 'cpu');
        if (optimized) {
            await run('optimized', 2, 2, 'cpu', { executable: native });
            await run('three_seeds', 3, 2, 'cpu', { executable: native });
            await run('wide', 3, 4, 'cpu', { executable: native });
        }
        if (gpus.length) {
            if (gpus.length > 1) for (const device of gpus)
                await run('cuda_' + device, 1, 2, 'cuda', undefined, [device]);
            await run('cuda', 2, 2, 'cuda');
            await run('mixed', 2, 2, 'mixed');
        }
        return reports;
    } finally { await fs.rm(dir, {recursive: true, force: true}); }
}

if (require.main === module) benchmark(bounds(Number(process.argv[2] ?? 256), 2048, 'decisions'),
    process.argv.slice(3).map(Number)).catch(error => {console.error(error); process.exitCode = 1;});
module.exports = {benchmark};
