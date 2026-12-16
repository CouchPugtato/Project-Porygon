'use strict';

const fs = require('node:fs/promises');
const path = require('node:path');
const {identity, read, digest, publish} = require('./entity_trial');
const {train, evaluate, checkCursor, summarize, resume} = require('./entity_scale');
const {assess} = require('./entity_confirmation');
const {hashFile} = require('./tactical_teacher_smoke');
const {writeJsonAtomic, acquireRunLock} = require('./counterfactual_rollout');

const base = path.resolve(__dirname, '../models/diagnostics');
const file = name => path.join(base, 'run_0469_entity_100k', name);
const source = name => path.join(base, 'run_0468_entity_scale', name);
const targets = [25000, 50000, 75000, 100000];

async function freeze() {
    const previous = await read(source('plan.json'));
    const {hashes} = await identity();
    for (const name of ['entity_teams.js', 'entity_confirmation.js', 'entity_scale.js', 'entity_continuation.js'])
        hashes[name] = await hashFile(path.join(__dirname, name));
    for (const [name, hash] of Object.entries(previous.hashes)) {
        if (name !== 'entity_scale.js' && hashes[name] !== hash) throw new Error('changed dependency ' + name);
    }
    const parents = [];
    for (const parent of previous.parents) {
        const state = await resume(source(parent.seed + '.json'), digest(previous), {});
        checkCursor(state, parent, previous.milestones);
        const last = state.snapshots.at(-1);
        if (last.decisions !== targets[0] || state.sha256 !== last.sha256 || await hashFile(last.checkpoint) !== last.sha256)
            throw new Error('invalid starting snapshot ' + parent.seed);
        parents.push({...parent, ...last, updates: state.training.at(-1).update.updates});
    }
    if (parents.map(p => p.seed).join() !== '46401,46402,46403') throw new Error('unexpected parent seeds');
    const plan = {...previous, parents, hashes, source_id: digest(previous), milestones: targets,
        training: {opponent: 'random', seed_offset: 4000000},
        development: {random: 64, tactical: 32, seed: 8000000},
        confirmation: {random: 448, tactical: 112, seed: 9000000},
        scope: 'fresh battle seeds on the same held out teams as the previous scale experiment',
        secondary: 'report each seed separately and check whether at least two improve against random',
        stage_seconds: 7200, cap_seconds: 14400};
    const saved = await read(file('plan.json'));
    if (saved && digest(saved) !== digest(plan)) throw new Error('continuation plan changed');
    if (!saved) await writeJsonAtomic(file('plan.json'), plan);
    return {...plan, id: digest(plan), file};
}

// bounded manifests for each block of training
function block(ctx, i) {
    const milestones = ctx.milestones.slice(i - 1, i + 1);
    const offset = ctx.training.seed_offset + (i - 1) * 1000000;
    const stage = ctx.stages?.[i - 1];
    return {...ctx, milestones, id: digest([ctx.id, milestones]), teams: stage?.teams ?? ctx.teams,
        training: {...ctx.training, seed_offset: offset, tactical: stage?.tactical ?? 0},
        file: name => ctx.file(milestones[1] + '_' + name)};
}

function trainingReport(state) {
    const rows = state.training;
    const count = state.consumed - state.snapshots[0].decisions;
    const mean = key => rows.reduce((s, r) => s + r.update[key] * r.update.accepted, 0) / count;
    const seconds = rows.reduce((s, r) => s + r.seconds, 0);
    return {seed: state.seed, decisions: state.consumed, seconds, decisions_per_second: count / seconds,
        entropy: mean('updated_entropy'), kl: mean('kl'), critic_mse: mean('updated_terminal_mse'),
        ...summarize(rows.map(r => ({...r.game, actions: r.actions})))};
}

async function measure(ctx, models, split) {
    const summary = [];
    const random = [];
    const tactical = [];
    for (const model of models) {
        for (const opponent of ['random', 'tactical']) {
            const games = await evaluate(ctx, model, model, split, opponent);
            summary.push({seed: model.seed, decisions: model.decisions, opponent, ...summarize(games)});
            if (opponent === 'random') random.push(...games);
            else tactical.push(...games);
        }
    }
    if (split === 'development') return summary;
    const result = assess(random, ctx.confirmation.random);
    result.scope = ctx.scope;
    result.improved_seeds = result.per_seed.filter(row => row.trained_wins > row.initial_wins).length;
    const transfer = assess(tactical, ctx.confirmation.tactical);
    return {summary, result, tactical: {gain: transfer.mean_score_gain, interval: transfer.interval}};
}

async function advance(ctx) {
    const targets = ctx.milestones;
    let models = ctx.parents;
    const candidates = [];
    for (let i = 1; i < targets.length; i++) {
        const stage = block(ctx, i);
        const name = stage.file('report.json');
        const report = await resume(name, stage.id, {training: [], models: []});
        if (report.complete) {
            candidates.push(report);
            models = report.models;
            continue;
        }
        if (i === 1) report.baseline = await measure(ctx, models, 'development');
        for (const parent of models) {
            const state = await train(stage, parent, targets[i]);
            report.training.push(trainingReport(state));
            report.models.push({...parent, ...state.snapshots.at(-1), updates: state.training.at(-1).update.updates});
        }
        report.development = await measure(ctx, report.models, 'development');
        report.complete = true;
        await publish(name, report);
        console.table(report.development);
        console.log('Completed', targets[i], 'decisions per seed');
        return;
    }
    const selection = ctx.select ? ctx.select(candidates) : null;
    if (selection) await publish(ctx.file('selection.json'), {id: ctx.id, ...selection});
    const confirmation = await measure(ctx, [...ctx.parents, ...models], 'confirmation');
    if (selection) confirmation.selected = await measure(ctx, [...ctx.parents, ...selection.models], 'confirmation');
    await publish(ctx.file('confirmation.json'), {id: ctx.id, ...confirmation});
    console.table(confirmation.summary);
    console.log(JSON.stringify(confirmation.result));
}

async function main(mode, experiment = {file, freeze}) {
    if (!['prepare', 'next'].includes(mode)) throw new Error('expected prepare or next');
    const {file, freeze} = experiment;
    await fs.mkdir(file(''), {recursive: true});
    const lock = await acquireRunLock(file(''));
    try {
        const ctx = await freeze();
        const budget = file('budget.json');
        const prior = (await read(budget))?.seconds ?? 0;
        console.log('Verified parents', ctx.parents.map(p => p.seed + '/' + p.updates).join(' '),
            'remaining', Math.floor(ctx.cap_seconds - prior) + 's');
        if (mode === 'prepare') return;
        if (await read(file('confirmation.json'))) {
            const final = await resume(file('confirmation.json'), ctx.id, {});
            console.log(JSON.stringify(final.result));
            return;
        }
        const disk = await fs.statfs(base);
        if (disk.bavail * disk.bsize < 24 * 1024 ** 3)
            throw new Error('less than 24 GiB available');
        const start = performance.now();
        const elapsed = () => (performance.now() - start) / 1000;
        const limit = Math.min(ctx.stage_seconds, ctx.cap_seconds - prior);
        let lastSave = -60;
        function saveTime() {
            lastSave = elapsed();
            return writeJsonAtomic(budget, {seconds: prior + lastSave});
        }
        try {
            await advance({...ctx, async check() {
                if (elapsed() + 180 >= limit) throw new Error('time budget reached at a resumable boundary');
                if (elapsed() - lastSave >= 60) {
                    await saveTime();
                    console.log('[continuation]', Math.round(elapsed()) + 's elapsed', Math.floor(limit - elapsed()) + 's left in slice');
                }
            }});
        } finally { await saveTime(); }
    } catch (error) {
        if (error.failure) await writeJsonAtomic(file('failure.json'), error.failure);
        throw error;
    } finally { await lock.release(); }
}

if (require.main === module) main(process.argv[2]).catch(error => {console.error(error); process.exitCode = 1;});
module.exports = {block, trainingReport, advance, main, measure};
