'use strict';

const fs = require('node:fs/promises');
const path = require('node:path');
const os = require('node:os');
const {train: reference} = require('../tools/entity_scale');
const {read, digest} = require('../tools/entity_trial');
const {parallel, resources, bounds} = require('./scheduler');
const {train, validate} = require('./run');

async function benchmark(decisions, gpus) {
    const defaults = await read(path.join(__dirname,'trial.json'));
    const {parents, teams} = await read(defaults.source);
    const deadline = Date.now() + 600000;
    const dir = await fs.mkdtemp(path.join(os.tmpdir(),'porygon-bench-'));
    const reports = [];
    try {
        async function run(label, workers, batch, backend) {
            const config = {...defaults, decisions, batch, backend, seedWorkers: workers,
                gpus: backend === 'cpu' ? [] : gpus};
            validate(config);
            const limits = await resources(config);
            const file = name => path.join(dir, label + '_' + name);
            const id = digest(config);
            const started = performance.now();
            const models = await parallel(parents, workers, limits, deadline, async (parent,lane) => {
                if (label === 'reference') {
                    const goal = parent.decisions + decisions;
                    const state = await reference({teams, id, file, check: lane.check,
                        training: {seed_offset: config.trainingSeed + lane.index * 1000000 - parent.seed * 10000,
                            tactical: config.tacticalPercent}, milestones: [parent.decisions, goal]}, parent, goal);
                    return state.sha256;
                }
                return (await train({teams, id, config, file}, parent, lane)).model.sha256;
            });
            const seconds = (performance.now() - started) / 1000;
            const bytes = (await Promise.all((await fs.readdir(dir)).filter(n => n.startsWith(label + '_'))
                .map(async name => (await fs.stat(path.join(dir,name))).size))).reduce((a,b) => a + b, 0);
            const rate = decisions * parents.length / seconds;
            const report = {label, seconds, rate, bytes, models, pauses: [...limits.pauses]};
            if (label === 'resident' && digest(models) !== digest(reports[0].models))
                throw Error('resident checkpoint mismatch');
            reports.push(report);
            console.log(label, seconds.toFixed(2) + 's', rate.toFixed(2), 'decisions per second',
                (bytes / 1048576).toFixed(1), 'MiB retained', report.pauses.length ? 'resource limited' : 'unpaused');
        }
        await run('reference', 1, 1, 'cpu');
        await run('resident', 2, 1, 'cpu');
        await run('batched', 2, 2, 'cpu');
        if (gpus.length) {
            await run('cuda', 2, 2, 'cuda');
            await run('mixed', 2, 2, 'mixed');
        }
        return reports;
    } finally { await fs.rm(dir, {recursive: true, force: true}); }
}

if (require.main === module) benchmark(bounds(Number(process.argv[2] ?? 256), 2048, 'decisions'),
    process.argv.slice(3).map(Number)).catch(error => {console.error(error); process.exitCode = 1;});
module.exports = {benchmark};
