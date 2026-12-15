'use strict';

const fs = require('node:fs/promises');
const path = require('node:path');
const {createHash} = require('node:crypto');
const {battle, identity, verify} = require('./entity_trial');
const {hashFile} = require('./tactical_teacher_smoke');
const {acquireRunLock, writeJsonAtomic} = require('./counterfactual_rollout');
const {computeComparison} = require('./hybrid_benchmark');

const root = path.resolve(__dirname, '..');
const digest = value => createHash('sha256').update(JSON.stringify(value)).digest('hex');
const seeds = [46401, 46402, 46403];
const score = game => game.result.result === 'win' ? 1 : game.result.result === 'draw' ? 0.5 : 0;

// shared battle blocks average across the fixed training seeds before uncertainty estimation
function assess(games, perModel = 200) {
    if (games.length !== perModel * seeds.length * 2) throw new Error('incomplete confirmation');
    const rows = new Map();
    for (const game of games) {
        const key = [game.training_seed, game.profile, game.index].join('/');
        if (rows.has(key) || !seeds.includes(game.training_seed) ||
            !['initial', 'trained'].includes(game.profile) || !Number.isInteger(game.index) ||
            game.index < 0 || game.index >= perModel || game.status !== 'completed' ||
            game.choice_rejections.length || !['win', 'loss', 'draw'].includes(game.result.result))
            throw new Error('invalid confirmation record');
        rows.set(key, game);
    }
    const deltas = [];
    for (let block = 0; block < perModel / 2; block++) {
        let delta = 0;
        for (const seed of seeds) for (let side = 0; side < 2; side++) {
            const at = profile => rows.get([seed, profile, 2 * block + side].join('/'));
            delta += score(at('trained')) - score(at('initial'));
        }
        deltas.push(delta / (2 * seeds.length));
    }
    const mean = deltas.reduce((a, b) => a + b, 0) / deltas.length;
    const error = deltas.length < 30 ? null : 1.984217 * Math.sqrt(deltas.reduce((sum, d) =>
        sum + (d - mean) ** 2, 0) / (deltas.length - 1) / deltas.length);
    const interval = error === null ? null : {low: mean - error, high: mean + error};
    const perSeed = seeds.map(seed => {
        const subset = games.filter(game => game.training_seed === seed);
        const wins = profile => subset.filter(game => game.profile === profile && game.result.result === 'win').length;
        return {seed, initial_wins: wins('initial'), trained_wins: wins('trained'), games_per_model: perModel,
            paired: computeComparison(subset, 'initial', 'trained').random};
    });
    return {games: games.length, invalid: 0, blocks: deltas.length, mean_score_gain: mean, interval,
        confirmed: mean >= 0.03 && interval !== null && interval.low > 0,
        scope: 'fixed three training seeds and restricted held out teams against random',
        per_seed: perSeed};
}

async function read(file) {
    try { return JSON.parse(await fs.readFile(file, 'utf8')); }
    catch (error) { if (error.code !== 'ENOENT') throw error; }
}

async function main() {
    const directory = path.join(root, 'models/diagnostics/run_0467_entity_learning_confirmation');
    const source = path.join(root, 'models/diagnostics/run_0466_entity_learning_5000');
    await fs.mkdir(directory, {recursive: true});
    const lock = await acquireRunLock(directory);
    try {
        const models = [];
        for (const seed of seeds) {
            const saved = await read(path.join(source, 'entity_' + seed + '.json'));
            const state = verify(saved, saved.state.contract);
            if (state.consumed !== 5000 || state.family !== 'entity') throw new Error('unexpected training state');
            for (const profile of ['initial', 'trained']) {
                const checkpoint = profile === 'initial' ? path.join(source, 'entity_' + seed + '_initial.bin') :
                    state.snapshots.find(row => row.decisions === 5000).checkpoint;
                const sha256 = await hashFile(checkpoint);
                if (profile === 'trained' && sha256 !== state.sha256) throw new Error('trained checkpoint changed');
                models.push({seed, profile, checkpoint, sha256, contract: state.contract});
            }
        }
        const plan = {identity: await identity(), driver_sha256: await hashFile(__filename), models,
            games_per_model: 200, battle_seed: 846701, cap_seconds: 7200,
            hypothesis: 'mean trained score gain at least three percentage points and paired interval above zero',
            uncertainty: 'average all three seeds within each matched side swap block then t99 multiplier 1.984217',
            selection: 'all three final checkpoints frozen before collection', promotion: false};
        const planFile = path.join(directory, 'plan.json');
        const previous = await read(planFile);
        if (previous && digest(previous) !== digest(plan)) throw new Error('confirmation identity changed');
        if (!previous) await writeJsonAtomic(planFile, plan);
        const reportFile = path.join(directory, 'benchmark.json');
        const saved = await read(reportFile);
        if (saved && (saved.checksum !== digest(saved.games) || saved.plan !== digest(plan)))
            throw new Error('confirmation records changed');
        const games = saved?.games || [];
        const jobs = [];
        for (let index = 0; index < plan.games_per_model; index++)
            for (const model of models) jobs.push({model, index});
        if (games.length > jobs.length || games.some((game, i) => game.index !== jobs[i].index ||
            game.training_seed !== jobs[i].model.seed || game.profile !== jobs[i].model.profile))
            throw new Error('confirmation schedule changed');
        const deadline = Date.now() + plan.cap_seconds * 1000;
        for (let job = games.length; job < jobs.length; job++) {
            if (Date.now() + 150000 >= deadline) throw new Error('confirmation time budget reached');
            const {model, index} = jobs[job];
            const {game} = await battle(model.checkpoint, model.contract, '-', plan.battle_seed, index, false);
            games.push({...game, profile: model.profile, training_seed: model.seed});
            await writeJsonAtomic(reportFile, {plan: digest(plan), games, checksum: digest(games)});
            if (games.length % 24 === 0) console.log('[entity-confirmation]', games.length + '/' + jobs.length, 'games');
        }
        const assessment = assess(games);
        await writeJsonAtomic(path.join(directory, 'assessment.json'), assessment);
        console.log(JSON.stringify(assessment, null, 2));
    } catch (error) {
        if (error.failure) await writeJsonAtomic(path.join(directory, 'failure.json'), error.failure);
        throw error;
    } finally { await lock.release(); }
}

if (require.main === module) main().catch(error => { console.error(error); process.exitCode = 1; });
module.exports = {assess};
