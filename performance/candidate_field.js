'use strict';

const { mkdir } = require('node:fs/promises');
const { Worker } = require('node:worker_threads');
const { dirname } = require('node:path');
const { assignment, setup, select, summarize, verify } = require('./candidate_trial');
const { acquireRunLock } = require('../tools/counterfactual_rollout');
const { opponents } = require('./decision_suite');
const { regression } = require('./opponent_result');
const { verified } = require('./native');
const { freeze } = require('./matched_scale');
const { digest } = require('../tools/entity_trial');
const { player } = require('./champions');
const { stage } = require('./opponent_games');
const { estimate } = require('./rollout_report');

async function compareControl(context, plan, winner, opponent, assign = assignment) {
    const { path, draws, id } = assign(plan, winner, 'field', opponent);
    const incumbent = plan.incumbent ?? plan.champion;
    if (incumbent !== context.policy.id) throw Error('different control policy');
    const directory = path + '/control';
    const assignments = draws.map((draw, index) => ({ ...draw, i: index }));
    const rows = await stage(directory, digest([id, incumbent]), assignments, async (draw, check) => {
        const agent = await player(context, draw.lane, draw.search, check);
        try {
            const match = await agent.game(0, null, 'native', draw.seed, draw.index, opponent, null);
            return { score: (1 + match.result.reward) / 2, disclosures: match.choice_rejections.length,
                deadlines: agent.records.filter(record => record.reason === 'deadline').length };
        } finally {
            await agent.close();
        }
    });
    const differences = [];
    for (const { draw, result } of rows) {
        const saved = await verified(path + '/' + draw.i + '.json');
        const game = saved.game ?? saved.result;
        const index = saved.index ?? saved.draw?.i;
        if (saved.id !== id || index !== draw.i || result.deadlines ||
            Object.keys(draws[draw.i]).some(key => game[key] !== draw[key])) throw Error('invalid matched control');
        differences.push({ lane: draw.lane, pair: Math.floor(draw.index / 2), delta: game.score - result.score });
    }
    const pairs = Object.values(Object.groupBy(differences, row => row.lane + '/' + row.pair));
    const report = { id, opponent, games: rows.length, incumbentScore: rows.reduce((sum, row) => sum + row.result.score, 0),
        better: differences.filter(row => row.delta > 0).length, worse: differences.filter(row => row.delta < 0).length,
        pairedDelta: estimate(pairs.map(([first, second]) => (first.delta + second.delta) / 2)) };
    await freeze(directory + '/report.json', report);
    return report;
}

async function benchmark(plan, variant, opponent) {
    const stage = 'field';
    const { draws, path, id } = assignment(plan, variant, stage, opponent);
    await mkdir(path, { recursive: true });
    const cancelled = new Int32Array(new SharedArrayBuffer(4));
    const deadline = Date.now() + 6900000;
    const tasks = [0, 1].map(lane => new Promise((resolve, reject) => {
        const workerData = { variant, stage, opponent, identity: id, lane, deadline, cancelled, start: 0, stop: draws.length };
        const worker = new Worker(require.resolve('./candidate_trial'), { workerData });
        worker.once('error', reject);
        worker.once('exit', code => code ? reject(Error('field worker failed')) : resolve());
    }).catch(error => {
        Atomics.store(cancelled, 0, 1);
        throw error;
    }));
    for (const result of await Promise.allSettled(tasks)) if (result.status === 'rejected') throw result.reason;
    return summarize(plan, variant, stage, opponent);
}

async function main(opponent) {
    if (opponent === 'response-controls') {
        const trial = require('./response_trial');
        const context = await require('./champions').load('run_0591');
        const plan = await trial.protocol(context);
        const winner = await trial.select(plan);
        for (const name of ['random', 'tactical']) {
            await trial.summarize(plan, winner, 'field', name);
            console.log(await compareControl(context, plan, winner, name, trial.assignment));
        }
        return;
    }
    if (!['report', 'controls', ...opponents].includes(opponent)) throw Error('unknown field opponent');
    const { context, plan } = await setup();
    const winner = await select(plan);
    if (!winner) throw Error('no screen winner');
    const directory = dirname(assignment(plan, winner, 'confirm', 'champion').path);
    const lock = await acquireRunLock(directory);
    try {
        if (digest(await verified(directory + '/plan.json')) !== digest(plan)) throw Error('changed experiment');
        const confirmation = await summarize(plan, winner, 'confirm');
        if (opponent === 'controls') {
            for (const name of ['random', 'tactical']) console.log(await compareControl(context, plan, winner, name));
            return;
        }
        if (opponent !== 'report') {
            const report = await benchmark(plan, winner, opponent);
            console.log(opponent, report.valid, report.score, report.stats.p95Ms);
            return;
        }
        const field = {};
        for (const name of opponents) field[name] = await summarize(plan, winner, 'field', name);
        const previous = await verified('models/diagnostics/run_0591_breadth_review/verified_result.json');
        if (digest(previous) !== plan.incumbent) throw Error('different reference');
        const random = regression(field.random.score, previous.field.random.score);
        const result = await verify();
        await freeze(directory + '/field_diagnostic.json', { plan, winner, confirmation, field, random, confirmed: result.confirmed });
        console.log({ winner, confirmed: result.confirmed, random });
    } finally {
        await lock.release();
    }
}

if (require.main === module) main(process.argv[2]).catch(error => { console.error(error); process.exitCode = 1; });
