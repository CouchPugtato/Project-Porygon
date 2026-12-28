'use strict';

const os = require('node:os');
const { mkdir, stat } = require('node:fs/promises');
const { Worker, workerData } = require('node:worker_threads');
const { load, player } = require('./champions');
const { beginCandidate } = require('./candidate_search');
const { file } = require('./candidate_fit');
const { verified } = require('./native');
const { freeze } = require('./matched_scale');
const { assess } = require('./review_match');
const { schedule, configure, opponentFor, opponents } = require('./decision_suite');
const { validate } = require('./belief_audit');
const { regression } = require('./opponent_result');
const { resources } = require('./scheduler');
const { battleCapacity, interruption } = require('./intervention_trial');
const { acquireRunLock } = require('../tools/counterfactual_rollout');
const { hashFile } = require('../tools/tactical_teacher_smoke');
const { digest } = require('../tools/entity_trial');

const variants = ['ranking', 'allocation', 'combined'];
const base = 1410000000;
const directory = 'models/diagnostics/run_0598_candidate_trial';

async function setup() {
    const context = await load('run_0591');
    const fit = await verified(file);
    const sources = await Promise.all(['./candidate_ranker', './candidate_search', './candidate_trial',
        './decision_suite', './review_match'].map(name => hashFile(require.resolve(name))));
    if (fit.champion !== context.policy.id || fit.implementation !== sources[0]) throw Error('different ranker inputs');
    const plan = { incumbent: context.policy.id, context: context.ctx.id, fit: digest(fit), variants, base, sources };
    return { context, fit, plan };
}

async function play(context, fit, variant, draw, check, fieldContext) {
    const candidate = await player(context, draw.lane, draw.search, check);
    let control;
    try {
        beginCandidate(context, candidate.config, variant === 'allocation' ? null : fit.model, variant !== 'ranking');
        let checked = 0;
        const audit = candidate.config.audit;
        candidate.config.audit = (view, worlds, command, record) => {
            audit(view, worlds, command, record);
            if (draw.index < 2) for (const world of worlds) {
                validate(view, world, command);
                checked++;
            }
        };
        if (draw.opponent === 'champion') control = await player(context, draw.lane, draw.search, check);
        else {
            const config = { ...fieldContext.config, check };
            configure(fieldContext, config, draw);
            control = await opponentFor(fieldContext, draw.opponent, draw.lane, config);
        }
        const [first, second] = draw.reverse ? [control, candidate] : [candidate, control];
        const started = performance.now();
        const match = await first.game(0, null, 'native', draw.seed, draw.index, second ? 'historical' : draw.opponent, second);
        return { ...draw, score: (1 + match.result.reward * (draw.reverse ? -1 : 1)) / 2,
            seconds: (performance.now() - started) / 1000, checked, confirmed: match.choice_rejections.length,
            records: candidate.records, control: control?.records ?? [] };
    } finally {
        await Promise.all([candidate.close(), control?.close()]);
    }
}

function assignment(plan, variant, stage, opponent) {
    const attempt = variants.indexOf(variant);
    const draws = schedule(stage, opponent, attempt, base);
    return { draws, attempt, id: digest([plan, variant, draws]), path: directory + '/' + variant + '_' + stage + '_' + opponent };
}

async function work({ variant, stage, opponent, identity, lane, deadline, cancelled, start, stop }) {
    const { context, fit, plan } = await setup();
    const { path, draws, id } = assignment(plan, variant, stage, opponent);
    if (identity !== id) throw Error('worker plan mismatch');
    const fieldContext = opponent === 'challenger572' ? await require('./advice_trial').setup() : context.ctx;
    const { gate } = await resources(require('./trial.json'));
    const active = () => Date.now() < deadline && !Atomics.load(cancelled, 0);
    async function check() {
        if (!active()) throw Error('trial paused');
        await battleCapacity(gate, deadline);
        if (os.freemem() < 4 * 1024 ** 3) throw Error('memory reserve exhausted');
    }
    const started = Date.now();
    let computed = 0;
    for (let index = start + lane; index < stop; index += 2) {
        const filename = path + '/' + index + '.json';
        if (await stat(filename).catch(error => { if (error.code !== 'ENOENT') throw error; })) {
            const saved = await verified(filename);
            if (saved.id !== id || saved.index !== index) throw Error('different saved trial');
            continue;
        }
        for (;;) {
            if (!active() || await gate.waitForCapacity(active) === false) throw Error('experiment paused');
            try {
                await check();
                const game = await play(context, fit, variant, draws[index], check, fieldContext);
                await freeze(filename, { id, index, game });
                break;
            } catch (error) {
                if (!error.message.includes(interruption)) throw error;
            }
        }
        if (++computed % 24 === 0) {
            const elapsed = (Date.now() - started) / 1000;
            console.log(variant, stage, opponent, 'worker', lane, 'index', index, '/', stop,
                'elapsed', Math.round(elapsed) + 's', 'eta', Math.round(elapsed * (stop - index - 1) / (2 * computed)) + 's');
        }
    }
}

async function summarize(plan, variant, stage, opponent = 'champion') {
    const { path, draws, attempt, id } = assignment(plan, variant, stage, opponent);
    const games = [];
    for (const index of draws.keys()) {
        const saved = await verified(path + '/' + index + '.json');
        if (saved.id !== id || saved.index !== index) throw Error('unmatched game');
        games.push(saved.game);
    }
    const result = assess(games, stage, opponent, attempt, base);
    const strategic = games.flatMap(game => game.records.filter(record => record.review?.strategic));
    const report = { id, variant, stage, opponent, ...result, reviews: strategic.length,
        branches: strategic.reduce((sum, record) => sum + record.review.branches, 0) };
    await freeze(path + '/report.json', report);
    return report;
}

async function select(plan) {
    const results = [];
    for (const variant of variants) results.push(await summarize(plan, variant, 'screen'));
    return results.filter(result => result.advance).sort((first, second) =>
        second.score.score - first.score.score || first.stats.meanMs - second.stats.meanMs)[0]?.variant;
}

async function run(variant, stage, opponent = 'champion', part = 1) {
    const { plan } = await setup();
    const { path, draws, id } = assignment(plan, variant, stage, opponent);
    if (stage !== 'screen' && variant !== await select(plan)) throw Error('not the screen winner');
    if (stage === 'field' && !(await summarize(plan, variant, 'confirm')).advance) throw Error('confirmation failed');
    const size = stage === 'confirm' ? 1200 : draws.length;
    const start = (part - 1) * size;
    if (!Number.isInteger(start) || start < 0 || start >= draws.length) throw Error('invalid trial part');
    await mkdir(path, { recursive: true });
    const lock = await acquireRunLock(directory);
    try {
        await freeze(directory + '/plan.json', plan);
        const cancelled = new Int32Array(new SharedArrayBuffer(4));
        const deadline = Date.now() + 6900000;
        const tasks = [0, 1].map(lane => new Promise((resolve, reject) => {
            const worker = new Worker(__filename, { workerData: { variant, stage, opponent, lane, deadline,
                identity: id, start, stop: start + size, cancelled } });
            worker.once('error', reject);
            worker.once('exit', code => code ? reject(Error('trial worker failed')) : resolve());
        }).catch(error => { Atomics.store(cancelled, 0, 1); throw error; }));
        for (const result of await Promise.allSettled(tasks)) if (result.status === 'rejected') throw result.reason;
        if (start + size === draws.length) console.log(await summarize(plan, variant, stage, opponent));
    } finally {
        await lock.release();
    }
}

async function verify() {
    const { plan } = await setup();
    const winner = await select(plan);
    if (!winner) return { confirmed: false, reason: 'no screen winner' };
    const confirmation = await summarize(plan, winner, 'confirm');
    if (!confirmation.advance) return { winner, confirmed: false, confirmation };
    const field = {};
    for (const opponent of opponents) field[opponent] = await summarize(plan, winner, 'field', opponent);
    const previous = await verified('models/diagnostics/run_0591_breadth_review/verified_result.json');
    if (digest(previous) !== plan.incumbent) throw Error('different field reference');
    const random = regression(field.random.score, previous.field.random.score);
    const confirmed = !random.regressed && opponents.every(opponent => field[opponent].valid);
    const result = { plan, winner, confirmation, field, random, confirmed };
    await freeze(directory + '/verified_result.json', result);
    return result;
}

if (require.main === module) {
    const [, , variant, stage, opponent, part] = process.argv;
    const job = workerData ? work(workerData) : variant === 'verify' ? verify().then(console.log) :
        run(variant, stage, opponent, Number(part ?? 1));
    job.catch(error => { console.error(error); process.exitCode = 1; });
}

module.exports = { assignment, play, setup, run, summarize, select, verify, variants };
