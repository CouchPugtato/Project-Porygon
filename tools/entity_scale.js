'use strict';

const fs = require('node:fs/promises');
const path = require('node:path');
const {battle, native, identity, verify, read, publish, digest, targetingStats} = require('./entity_trial');
const {pool, matchup} = require('./entity_teams');
const {assess} = require('./entity_confirmation');
const {hashFile} = require('./tactical_teacher_smoke');
const {acquireRunLock, writeJsonAtomic} = require('./counterfactual_rollout');

const base = path.resolve(__dirname, '../models/diagnostics');
const file = name => path.join(base, 'run_0468_entity_scale', name);
const milestones = [5000, 5500, 10000, 15000, 20000, 25000];

async function freeze() {
    const previous = await read(path.join(base, 'run_0467_entity_learning_confirmation/plan.json'));
    const {task, hashes} = await identity();
    for (const name of Object.keys(hashes)) {
        if (name !== 'tools/entity_trial.js' && previous.identity.hashes[name] !== hashes[name])
            throw new Error('parent dependency changed ' + name);
    }
    for (const name of ['entity_scale.js', 'entity_teams.js', 'entity_confirmation.js'])
        hashes[name] = await hashFile(path.join(__dirname, name));
    const parents = [];
    for (const model of previous.models.filter(row => row.profile === 'trained')) {
        const saved = await read(path.join(base, 'run_0466_entity_learning_5000', 'entity_' + model.seed + '.json'));
        const state = verify(saved, model.contract);
        if (state.consumed !== 5000 || state.sha256 !== model.sha256 || await hashFile(model.checkpoint) !== model.sha256)
            throw new Error('parent checkpoint changed');
        parents.push({...model, updates: state.training.at(-1).update.updates});
    }
    if (parents.map(p => p.seed).join() !== '46401,46402,46403') throw new Error('unexpected parents');
    const plan = {parents, hashes, teams: pool(), format: task.format, objective: task.objective, features: task.features,
        milestones, training: {opponent: 'random', seed_offset: 1000000},
        development: {random: 32, tactical: 32, seed: 2000000},
        confirmation: {random: 200, tactical: 32, seed: 3000000},
        primary: 'all final models versus parents against random on confirmation teams with gain at least three points and positive lower paired block bound',
        cap_seconds: 14400, promotion: false};
    const saved = await read(file('plan.json'));
    if (saved && digest(saved) !== digest(plan)) throw new Error('scale plan changed');
    if (!saved) await writeJsonAtomic(file('plan.json'), plan);
    return {...plan, id: digest(plan)};
}

function actions(trace, count) {
    const parts = trace.filter(row => row.type === 'decision_accepted').slice(0, count)
        .flatMap(row => row.command.replace('/choose ', '').split(', '));
    return {...targetingStats(trace, count), switches: parts.filter(p => p.startsWith('switch ')).length,
        moves: parts.filter(p => p.startsWith('move ')).length, tera: parts.filter(p => p.includes('terastallize')).length};
}

function checkCursor(state, parent, targets = milestones) {
    let consumed = targets[0];
    for (const [i, {game, update}] of state.training.entries()) {
        const remaining = targets.find(n => n > consumed) - consumed;
        if (game.index !== i || game.decisions !== update.episode || !(update.accepted > 0) ||
            update.accepted !== Math.min(remaining, game.decisions) || update.updates !== parent.updates + 2 * (i + 1) ||
            update.consumed !== consumed + update.accepted || !Number.isFinite(update.kl) || update.kl > 0.05 ||
            !Number.isFinite(update.updated_entropy) || !Number.isFinite(update.updated_terminal_mse))
            throw new Error('invalid continuation at game ' + i);
        consumed = update.consumed;
    }
    if (state.consumed !== consumed || state.seed !== parent.seed ||
        state.snapshots.map(s => s.decisions).join() !== targets.filter(n => n <= consumed).join())
        throw new Error('inconsistent continuation cursor');
}

async function resume(name, id, initial) {
    const saved = await read(name);
    if (!saved) return {id, ...initial};
    if (saved.checksum !== digest(saved.state) || saved.state.id !== id) throw new Error('invalid resume ' + name);
    return saved.state;
}

// rotate opponent assignments across paired games and team slots
function opponentAt(index, percent = 0) {
    const pair = Math.floor(index / 2);
    const cycle = Math.floor(pair / 10);
    return (pair + 3 * cycle) % 10 < percent / 10 ? 'tactical' : 'random';
}

async function train(ctx, parent, goal) {
    const prefix = (ctx.file ?? file)(String(parent.seed));
    const initial = ctx.milestones[0];
    if (!ctx.milestones.includes(goal)) throw new Error('unknown training milestone');
    const manifest = prefix + '.json';
    const {checkpoint, sha256, seed, contract} = parent;
    const state = await resume(manifest, ctx.id, {seed, checkpoint, sha256, consumed: initial,
        snapshots: [{checkpoint, sha256, decisions: initial}], training: []});
    checkCursor(state, parent, ctx.milestones);
    if (await hashFile(state.checkpoint) !== state.sha256) throw new Error('active checkpoint changed');
    while (state.consumed < goal) {
        await ctx.check();
        const start = performance.now();
        const index = state.training.length;
        const sequence = prefix + '_' + index + '.seq';
        const next = prefix + '_slot' + index % 2 + '.bin';
        const {game, trace} = await battle(state.checkpoint, contract, sequence,
            ctx.training.seed_offset + seed * 10000, index, true, opponentAt(index, ctx.training.tactical),
            {teams: ctx.teams, pair: matchup('training', index)});
        await writeJsonAtomic(sequence + '.json', {behavior: state.sha256, game, trace});
        const update = await native('update', state.checkpoint, sequence, next, goal - state.consumed);
        const hash = await hashFile(next);
        if (hash === state.sha256) throw new Error('unchanged checkpoint');
        state.training.push({game, update, actions: actions(trace, update.accepted), sequence_sha256: await hashFile(sequence),
            seconds: (performance.now() - start) / 1000});
        state.consumed = update.consumed;
        state.checkpoint = next;
        state.sha256 = hash;
        if (state.consumed === goal) {
            const snapshot = prefix + '_' + goal + '.bin';
            await fs.copyFile(next, snapshot);
            if (await hashFile(snapshot) !== hash) throw new Error('snapshot copy failed');
            state.snapshots.push({decisions: goal, checkpoint: snapshot, sha256: hash});
        }
        checkCursor(state, parent, ctx.milestones);
        await publish(manifest, state);
        if (state.training.length % 50 === 0 || state.consumed === goal)
            console.log('[train]', seed, state.consumed + '/' + goal, 'decisions', state.training.length, 'games');
    }
    return state;
}

function summarize(games) {
    const sum = key => games.reduce((n, game) => n + game.actions[key], 0);
    const wins = games.filter(game => game.result.result === 'win').length;
    return {games: games.length, wins, win_rate: wins / games.length,
        draws: games.filter(game => game.result.result === 'draw').length,
        partner_targets: sum('damaging_partner_targets'), damaging_targets: sum('explicitly_targeted_damaging_moves'),
        switches: sum('switches'), moves: sum('moves'), tera: sum('tera')};
}

async function evaluate(ctx, parent, snapshot, split, opponent) {
    const {checkpoint, sha256, decisions} = snapshot;
    if (await hashFile(checkpoint) !== sha256) throw new Error('frozen checkpoint changed');
    const name = (ctx.file ?? file)([split, parent.seed, decisions, opponent].join('_') + '.json');
    const state = await resume(name, digest([ctx.id, sha256, split, opponent]), {games: []});
    const games = state.games;
    const limit = ctx[split][opponent];
    if (games.length > limit || games.some((game, i) => game.index !== i || game.opponent !== opponent ||
        game.training_seed !== parent.seed || game.seed !== ctx[split].seed)) throw new Error('invalid evaluation cursor');
    while (games.length < limit) {
        await ctx.check();
        const index = games.length;
        const schedule = {teams: ctx.teams, pair: matchup(split, index)};
        const {game, trace} = await battle(checkpoint, parent.contract, '-', ctx[split].seed, index, false, opponent, schedule);
        games.push({...game, training_seed: parent.seed, profile: decisions === ctx.milestones[0] ? 'initial' : 'trained',
            actions: actions(trace, game.decisions)});
        await publish(name, state);
        if (games.length === limit) console.log('[eval]', split, parent.seed, decisions, opponent, summarize(games).wins + '/' + limit);
    }
    return games;
}

async function run(ctx, stage) {
    const report = {training: [], development: [], confirmation: []};
    const random = [];
    for (const goal of [5500, 10000, 15000, 20000, 25000]) {
        for (const parent of ctx.parents) {
            const state = await train(ctx, parent, goal);
            const rows = state.training.filter(row => row.update.consumed <= goal);
            const seconds = rows.reduce((n, row) => n + row.seconds, 0);
            const mean = key => rows.reduce((n, row) => n + row.update[key] * row.update.accepted, 0) / (goal - 5000);
            report.training.push({seed: parent.seed, goal, seconds, decisions_per_second: (goal - 5000) / seconds,
                entropy: mean('updated_entropy'), kl: mean('kl'), critic_mse: mean('updated_terminal_mse'),
                ...summarize(rows.map(row => ({...row.game, actions: row.actions})))});
        }
        if (stage === 'gate') break;
        for (const parent of ctx.parents) {
            const state = await train(ctx, parent, goal);
            const snapshot = state.snapshots.find(s => s.decisions === (goal === 5500 ? 5000 : goal));
            for (const opponent of ['random', 'tactical']) {
                const games = await evaluate(ctx, parent, snapshot, 'development', opponent);
                report.development.push({seed: parent.seed, decisions: snapshot.decisions, opponent, ...summarize(games)});
            }
        }
        await writeJsonAtomic(file('training.json'), report);
    }
    if (stage === 'confirm') {
        for (const parent of ctx.parents) {
            const state = await train(ctx, parent, 25000);
            for (const snapshot of state.snapshots.filter(s => [5000, 25000].includes(s.decisions))) {
                for (const opponent of ['random', 'tactical']) {
                    const games = await evaluate(ctx, parent, snapshot, 'confirmation', opponent);
                    if (opponent === 'random') random.push(...games);
                    report.confirmation.push({seed: parent.seed, decisions: snapshot.decisions, opponent, ...summarize(games)});
                }
            }
        }
        report.assessment = {...assess(random), scope: 'three fixed seeds and eight unseen six member teams against random'};
        console.log(JSON.stringify(report.assessment));
    }
    await writeJsonAtomic(file(stage + '.json'), report);
}

async function main(stage) {
    if (!['gate','train','confirm'].includes(stage)) throw new Error('expected gate train or confirm');
    await fs.mkdir(file(''), {recursive: true});
    const lock = await acquireRunLock(file(''));
    const start = Date.now();
    try {
        const plan = await freeze();
        const budget = file('budget.json');
        const prior = (await read(budget))?.seconds ?? 0;
        const elapsed = () => (Date.now() - start) / 1000;
        const limit = Math.min(7200, plan.cap_seconds - prior);
        const timer = setInterval(() => console.log('[scale]', stage, Math.round(elapsed()) + 's elapsed'), 60000);
        try {
            await run({...plan, check() {
                if (elapsed() + 165 >= limit) throw new Error('experiment time limit approaching');
            }}, stage);
        } finally {
            clearInterval(timer);
            await writeJsonAtomic(budget, {seconds: prior + elapsed()});
        }
    } catch (error) {
        if (error.failure) await writeJsonAtomic(file('failure.json'), error.failure);
        throw error;
    } finally { await lock.release(); }
}

if (require.main === module) main(process.argv[2]).catch(error => {console.error(error.message); process.exitCode = 1;});
module.exports = {actions, checkCursor, summarize, train, evaluate, resume, opponentAt};
