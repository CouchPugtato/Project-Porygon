'use strict';

const fs = require('node:fs/promises');
const path = require('node:path');
const {Resident, executable, kernel} = require('./resident');
const {parallel, bounds, resources, profile} = require('./scheduler');
const {hashFile} = require('../tools/tactical_teacher_smoke');
const {acquireRunLock, writeJsonAtomic} = require('../tools/counterfactual_rollout');
const {opponentAt, resume, summarize} = require('../tools/entity_scale');
const {digest, identity, publish, read} = require('../tools/entity_trial');
const {assess} = require('../tools/entity_confirmation');

const root = path.resolve(__dirname, '..');
const now = () => performance.now() / 1000;

function validate(config) {
    if (!/^[a-zA-Z0-9_]+$/.test(config.run) || typeof config.run !== 'string') throw Error('invalid run name');
    for (const [key, limit] of Object.entries({decisions: 500000, seedWorkers: 3, evaluationWorkers: 20,
        batch: 4, snapshotBatches: 64, seconds: 7200, gamesPerOpponent: 2000,
        trainingSeed: 1000000000, evaluationSeed: 1000000000})) bounds(config[key], limit, key);
    if (config.gamesPerOpponent % 2 || ![0,10,20,30,40,50,60,70,80,90,100].includes(config.tacticalPercent))
        throw Error('invalid side pairing or opponent fraction');
    if (!['cpu','cuda','mixed'].includes(config.backend) || (config.backend === 'cpu') !== !config.gpus.length)
        throw Error('specify gpu indices only for cuda or mixed training');
    if (config.optimized !== undefined && typeof config.optimized !== 'boolean') throw Error('invalid native runtime selection');
}

async function verify(model) {
    if (await hashFile(model.checkpoint) !== model.sha256) throw Error('changed checkpoint ' + model.checkpoint);
}

async function collect(worker, plan, index, count, seed, split, opponent, history) {
    const start = now();
    const games = await Promise.all(Array.from({length: count}, (_, slot) =>
        worker.game(slot, plan.order?.(index + slot) ?? plan.teams, split, seed, index + slot,
            opponent ?? opponentAt(index + slot, plan.config.tacticalPercent), history,
            split === 'training' ? plan.pair?.(index + slot) : undefined)));
    return {games, collection: now() - start, inference: games.reduce((s,g) => s + g.inference, 0)};
}

async function train(plan, parent, lane) {
    const {config, file} = plan;
    const manifest = file(parent.seed + '.json');
    const state = await resume(manifest, digest([plan.id, parent.seed]), {model: parent, index: 0, batches: 0,
        generation: 0, rows: []});
    const goal = parent.decisions + config.decisions;
    if (state.index !== state.batches * config.batch || state.model.updates !== parent.updates + state.batches * 2 ||
        state.model.decisions > goal || state.model.seed !== parent.seed || state.rows.length !== state.batches ||
        state.rows.reduce((n,row) => n + row.decisions, parent.decisions) !== state.model.decisions)
        throw Error('inconsistent recovery state');
    await verify(state.model);
    if (state.model.decisions === goal) return state;
    const worker = new Resident(state.model, config.batch, config.backend, lane.uuid, plan.options);
    let history, historyHash;
    let consumed = state.model.decisions;
    try {
        const ready = await worker.receive(-1, 'ready');
        if (ready.consumed !== consumed || ready.updates !== state.model.updates) throw Error('checkpoint cursor mismatch');
        while (consumed < goal) {
            const wait = await lane.check() + (state.batches ? 0 : lane.wait);
            const match = plan.schedule?.(state.index, lane.index);
            if (match?.model && historyHash !== match.model.sha256) {
                if (history) await history.close();
                await verify(match.model);
                history = new Resident(match.model, config.batch, 'cpu', null, {executable:plan.options?.executable});
                const ready = await history.receive(-1, 'ready');
                if (ready.consumed !== match.model.decisions || ready.updates !== match.model.updates)
                    throw Error('historical checkpoint cursor mismatch');
                historyHash = match.model.sha256;
            }
            const batch = await collect(worker, plan, state.index, config.batch,
                config.trainingSeed + lane.index * 1000000, 'training', match?.opponent, history);
            const update = await worker.receive(-1, 'update', 'update ' + config.batch + ' ' + (goal - consumed));
            const count = batch.games.reduce((s,g) => s + g.decisions, 0);
            if (update.accepted !== Math.min(count, goal - consumed) || update.consumed !== consumed + update.accepted ||
                update.updates !== parent.updates + 2 * (state.batches + 1) || !Number.isFinite(update.kl) ||
                update.kl > 0.05) throw Error('inconsistent update');
            consumed = update.consumed;
            state.batches++;
            state.index += config.batch;
            const row = {decisions: update.accepted, games: config.batch, collection: batch.collection,
                inference: batch.inference, update: update.seconds, gpu: update.gpu, kl: update.kl, wait,
                imitationWeight:update.imitation_weight, history: match?.model?.sha256, outcomes: batch.games.map(g => [g.opponent, g.result.reward, g.decisions]),
                device: lane.uuid ?? 'cpu'};
            state.rows.push(row);
            if (state.batches % config.snapshotBatches && consumed < goal) continue;
            const start = now();
            // only the inactive slot can be replaced before publishing the new cursor
            const checkpoint = file(parent.seed + '_' + (++state.generation % 2) + '.bin');
            await worker.receive(-1, 'saved', 'save ' + checkpoint);
            state.model = {...parent, decisions: consumed, updates: update.updates, checkpoint, sha256: await hashFile(checkpoint)};
            row.storage = now() - start;
            await publish(manifest, state);
            console.log('[resident]', parent.seed, consumed + '/' + goal, 'decisions', state.index, 'games');
        }
    } finally { await Promise.all([worker.close(), history?.close()]); }
    return state;
}

async function evaluate(plan, jobs, limits, deadline) {
    const {config, file} = plan;
    const shards = [];
    const width = Math.min(config.evaluationWorkers, config.gamesPerOpponent / 2);
    for (const {model, label} of jobs) {
        await verify(model);
        for (const opponent of ['random','tactical']) for (let offset = 0; offset < width; offset++)
            shards.push({model, label, opponent, offset});
    }
    const results = await parallel(shards, config.evaluationWorkers, {...limits, slots: []}, deadline,
        async ({model, label, opponent, offset}, lane) => {
            const key = [model.seed, label, opponent, offset].join('_');
            const output = file(key + '.json');
            const state = await resume(output, digest([plan.id, key, model.sha256]), {games: []});
            const cursor = () => offset * 2 + state.games.length * width;
            if (cursor() >= config.gamesPerOpponent) return state.games;
            const worker = new Resident(model, 1, 'cpu', null, plan.options);
            try {
                await worker.receive(-1, 'ready');
                while (cursor() < config.gamesPerOpponent) {
                    await lane.check();
                    const index = cursor();
                    for (const side of [0,1]) {
                        const batch = await collect(worker, plan, index + side, 1, config.evaluationSeed,
                            plan.split ?? 'development', opponent);
                        state.games.push({...batch.games[0], training_seed: model.seed, profile: label, seconds: batch.collection});
                    }
                    if (state.games.length % 16 === 0 || cursor() >= config.gamesPerOpponent) await publish(output, state);
                }
            } finally { await worker.close(); }
            return state.games;
        });
    const games = results.flat();
    const summary = {};
    for (const opponent of ['random','tactical']) {
        const group = games.filter(g => g.opponent === opponent);
        const paired = assess(group.filter(g => g.profile !== 'parent'), config.gamesPerOpponent);
        const stats = label => summarize(group.filter(g => g.profile === label));
        summary[opponent] = {before: stats('initial'), after: stats('trained'),
            paired_gain: paired.mean_score_gain, interval: paired.interval};
        if (group.some(g => g.profile === 'parent')) {
            summary[opponent].parent = stats('parent');
            for (const label of ['initial','trained']) {
                const comparison = assess(group.filter(g => g.profile === 'parent' || g.profile === label)
                    .map(g => ({...g, profile: g.profile === 'parent' ? 'initial' : 'trained'})), config.gamesPerOpponent);
                summary[opponent][label + '_vs_parent'] = {gain: comparison.mean_score_gain, interval: comparison.interval};
            }
        }
    }
    return summary;
}

async function main(configPath = path.join(__dirname, 'trial.json')) {
    const config = configPath === '--throughput'
        ? { ...require('./trial.json'), ...require('./throughput.json'), run: 'resident_throughput_smoke',
            seedWorkers: 3, evaluationWorkers: 8, batch: 2, optimized: true }
        : await read(configPath);
    validate(config);
    const limits = await resources(config);
    const runtime = config.optimized ? path.join(root, 'build-local/throughput', path.basename(executable)) : executable;
    const file = name => path.join(root, 'models/diagnostics', config.run, name);
    await fs.mkdir(file(''), {recursive: true});
    const lock = await acquireRunLock(file(''));
    try {
        const source = await read(path.resolve(root, config.source));
        if (source.parents.map(p => p.seed).join() !== '46401,46402,46403') throw Error('unexpected seed set');
        const {hashes} = await identity();
        for (const name of [runtime, kernel, __filename, require.resolve('./resident'), require.resolve('./scheduler'),
            require.resolve('../tools/entity_scale'), require.resolve('../tools/entity_teams'), require.resolve('../tools/entity_confirmation')])
            hashes[path.relative(root,name)] = await hashFile(name);
        const plan = {config, hashes, source: digest(source), devices: limits.slots, teams: source.teams,
            parents: source.parents, evaluation: 'development only', promotion: false};
        const saved = await read(file('plan.json'));
        if (saved && digest(plan) !== digest(saved)) throw Error('run identity changed');
        if (!saved) await writeJsonAtomic(file('plan.json'), plan);
        const ctx = {...plan, file, options: {executable: runtime}, id: digest(plan)};
        const previous = await read(file('report.json'));
        if (previous) {
            const complete = await resume(file('report.json'), ctx.id, {});
            for (const model of complete.models) await verify(model);
            console.log('Already complete', complete.training);
            return;
        }
        const deadline = Date.now() + config.seconds * 1000;
        const offsets = await Promise.all(plan.parents.map(async p =>
            (await resume(file(p.seed + '.json'), digest([ctx.id, p.seed]), {batches: 0})).batches));
        const start = now();
        const states = await parallel(plan.parents, config.seedWorkers, limits, deadline, (p,lane) => train(ctx,p,lane));
        const seconds = now() - start;
        const rows = states.flatMap((s,i) => s.rows.slice(offsets[i]));
        const report = {models: states.map(s => s.model), training: profile(rows, seconds),
            resumed: offsets.some(Boolean), total_decisions: states.reduce((n,s,i) =>
                n + s.model.decisions - plan.parents[i].decisions, 0)};
        const evalStart = now();
        report.development = await evaluate(ctx, states.flatMap((s,i) => [
            {model: plan.parents[i], label: 'initial'}, {model: s.model, label: 'trained'}]), limits, deadline);
        report.evaluation_seconds = now() - evalStart;
        report.resource_pauses = [...limits.pauses];
        await publish(file('report.json'), {id: ctx.id, ...report});
        console.log(JSON.stringify(report.training), JSON.stringify(report.development));
    } finally { await lock.release(); }
}

if (require.main === module) main(process.argv[2]).catch(error => { console.error(error); process.exitCode = 1; });
module.exports = {train, evaluate, validate, main};
