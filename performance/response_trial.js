'use strict';

const { Worker, workerData, parentPort } = require('node:worker_threads');
const { once } = require('node:events');
const { freemem } = require('node:os');
const { digest } = require('../tools/entity_trial');
const { hashFile } = require('../tools/tactical_teacher_smoke');
const { load, player } = require('./champions');
const { attach, variants, forecastId, forecast } = require('./response_search');
const { stage } = require('./opponent_games');
const { schedule, configure, opponentFor, opponents } = require('./decision_suite');
const { verified } = require('./native');
const { validate } = require('./belief_audit');
const { assess } = require('./review_match');
const { regression } = require('./opponent_result');
const { freeze } = require('./matched_scale');
const { resources } = require('./scheduler');
const { battleCapacity, interruption } = require('./intervention_trial');

const directory = 'models/diagnostics/run_0603_response_search';
const base = 1710000000;

async function protocol(context) {
    const modules = ['./response_search', './response_trial', './opponent_policy', './review_match',
        './decision_suite', './weighted_search', './strategic_search', './expanded_actions'];
    const hashes = await Promise.all(modules.map(name => hashFile(require.resolve(name))));
    return { champion: context.policy.id, context: context.ctx.id, forecastId, variants, hashes, base };
}

function assignment(plan, variant, phase, opponent) {
    const attempt = variants.indexOf(variant);
    const draws = schedule(phase, opponent, attempt, base).map((draw, index) => ({ ...draw, i: index }));
    const path = [directory, variant, phase, opponent].join('/');
    return { path, draws, id: digest([plan, variant, draws]), attempt };
}

async function game(context, field, model, variant, draw, check) {
    const candidate = await player(context, draw.lane, draw.search, check);
    let control;
    try {
        const responses = attach(candidate, variant, model);
        let checked = 0;
        const observe = candidate.config.audit;
        candidate.config.audit = (view, worlds, command, record) => {
            observe(view, worlds, command, record);
            if (draw.index < 2) for (const world of worlds) {
                validate(view, world, command);
                checked++;
            }
        };
        if (draw.opponent === 'champion') control = await player(context, draw.lane, draw.search, check);
        else {
            const config = { ...field.config, check };
            configure(field, config, draw);
            control = await opponentFor(field, draw.opponent, draw.lane, config);
        }
        const [first, second] = draw.reverse ? [control, candidate] : [candidate, control];
        const started = performance.now();
        const match = await first.game(0, null, 'native', draw.seed, draw.index, second ? 'historical' : draw.opponent, second);
        return { ...draw, checked, responses, seconds: (performance.now() - started) / 1000,
            score: (1 + match.result.reward * (draw.reverse ? -1 : 1)) / 2, confirmed: match.choice_rejections.length,
            records: candidate.records, control: control?.records ?? [] };
    } finally { await Promise.all([candidate.close(), control?.close()]); }
}

async function serve({ plan, variant, opponent, deadline, cancelled }) {
    const context = await load('run_0591');
    if (digest(await protocol(context)) !== digest(plan)) throw Error('worker identity changed');
    const field = opponent === 'challenger572' ? await require('./advice_trial').setup() : context.ctx;
    const model = await forecast();
    const { gate } = await resources(require('./trial.json'));
    const active = () => Date.now() < deadline && !Atomics.load(cancelled, 0);
    async function check() {
        if (!active() || freemem() < 4 * 1024 ** 3) throw Error('battle worker paused');
        await battleCapacity(gate, deadline);
    }
    parentPort.on('message', async draw => {
        try {
            for (;;) {
                if (!active() || await gate.waitForCapacity(active) === false) throw Error('experiment paused');
                try {
                    await check();
                    parentPort.postMessage({ result: await game(context, field, model, variant, draw, check) });
                    return;
                } catch (error) {
                    if (!error.message.includes(interruption)) throw error;
                }
            }
        } catch (error) { parentPort.postMessage({ error }); }
    });
}

async function summarize(plan, variant, phase, opponent = 'champion') {
    const { path, draws, id, attempt } = assignment(plan, variant, phase, opponent);
    const games = [];
    for (const draw of draws) {
        const row = await verified(path + '/' + draw.i + '.json');
        if (row.id !== id || digest(row.draw) !== digest(draw)) throw Error('different battle assignment');
        games.push(row.result);
    }
    const metrics = assess(games, phase, opponent, attempt, base);
    const responses = {};
    for (const entry of games) for (const [mode, count] of Object.entries(entry.responses))
        responses[mode] = (responses[mode] ?? 0) + count;
    if (!responses.mirror && !responses.consensus) throw Error('no simulated responses');
    const report = { id, variant, phase, opponent, responses, ...metrics };
    await freeze(path + '/report.json', report);
    return report;
}

async function select(plan) {
    const screens = [];
    for (const variant of variants) screens.push(await summarize(plan, variant, 'screen'));
    return screens.filter(result => result.advance).sort((first, second) =>
        second.score.score - first.score.score || first.stats.meanMs - second.stats.meanMs)[0]?.variant;
}

async function run(variant, phase, opponent = 'champion', count) {
    const plan = await protocol(await load('run_0591'));
    if (phase !== 'screen' && variant !== await select(plan)) throw Error('not the screening winner');
    if (phase === 'field') await summarize(plan, variant, 'confirm');
    const { path, draws, id } = assignment(plan, variant, phase, opponent);
    count ??= draws.length;
    if (!Number.isInteger(count) || count < 1 || count > draws.length) throw Error('invalid game count');
    const pool = [];
    const cancelled = new Int32Array(new SharedArrayBuffer(4));
    const deadline = Date.now() + 6900000;
    try {
        await stage(path, id, draws.slice(0, count), async (draw, check, lane) => {
            await check();
            const worker = pool[lane] ??= new Worker(__filename, { workerData: { plan, variant, opponent, deadline, cancelled } });
            const pending = once(worker, 'message');
            worker.postMessage(draw);
            const [reply] = await pending;
            if (reply.error) throw reply.error;
            if (reply.result.i !== draw.i) throw Error('different returned game');
            return reply.result;
        });
    } finally {
        Atomics.store(cancelled, 0, 1);
        await Promise.all(pool.map(worker => worker.terminate()));
    }
    await freeze(directory + '/plan.json', plan);
    if (count === draws.length) {
        const report = await summarize(plan, variant, phase, opponent);
        console.log({ variant, phase, opponent, score: report.score, p95: report.stats.p95Ms,
            responses: report.responses, valid: report.valid, advance: report.advance });
    }
}

async function verify() {
    const plan = await protocol(await load('run_0591'));
    const winner = await select(plan);
    if (!winner) return { confirmed: false, reason: 'no screen winner' };
    const confirmation = await summarize(plan, winner, 'confirm');
    const field = {};
    for (const opponent of opponents) field[opponent] = await summarize(plan, winner, 'field', opponent);
    const previous = await verified('models/diagnostics/run_0591_breadth_review/verified_result.json');
    if (digest(previous) !== plan.champion) throw Error('different reference');
    const random = regression(field.random.score, previous.field.random.score);
    const confirmed = confirmation.advance && !random.regressed && opponents.every(opponent => field[opponent].valid);
    await freeze(directory + '/verified_result.json', { plan, winner, confirmation, field, random, confirmed });
    return { winner, confirmed, random };
}

if (require.main === module) {
    const [, , variant, phase, opponent, count] = process.argv;
    const job = workerData ? serve(workerData) : variant === 'verify' ? verify().then(console.log) :
        run(variant, phase, opponent, count ? Number(count) : undefined);
    job.catch(error => {
        if (workerData) parentPort.postMessage({ error });
        else console.error(error);
        process.exitCode = 1;
    });
}
module.exports = { game, protocol, assignment, run, select, summarize, verify };
