'use strict';

const fs = require('node:fs/promises');
const path = require('node:path');
const {createHash} = require('node:crypto');
const {performance} = require('node:perf_hooks');
const {isDeepStrictEqual} = require('node:util');
const {loadManifest} = require('./target_bundle');
const {collectGames} = require('./target_record_collection');
const {prepareRecords, diagnosticIdentity, runDiagnostic, trainerExecutable} = require('./action_record_learner');
const {hashFile} = require('./tactical_teacher_smoke');
const {writeJsonAtomic, acquireRunLock} = require('./counterfactual_rollout');
const {sourceIdentity} = require('./position_simulator_experiment');
const ROOT = path.resolve(__dirname, '..');
const digest = value => createHash('sha256').update(JSON.stringify(value)).digest('hex');

function validateCycle(config) {
    const keys = ['run_name', 'manifest', 'manifest_sha256', 'rounds', 'seed', 'learning_rate', 'max_seconds', 'objective'];
    if (config && Object.hasOwn(config, 'learner_variant')) keys.push('learner_variant');
    if (!config || Object.keys(config).length !== keys.length || keys.some(key => !Object.hasOwn(config, key)) ||
            !/^run_\d+_[a-z0-9_]+$/.test(config.run_name) || typeof config.manifest !== 'string' ||
            !/^[a-f0-9]{64}$/.test(config.manifest_sha256) || !Number.isInteger(config.rounds) || config.rounds < 1 || config.rounds >
                (config.learner_variant === 'extended_batch_v1' ? 48 : 16) ||
            !Number.isInteger(config.seed) || config.seed < 1 || config.seed > 2147400000 ||
            !Number.isFinite(config.learning_rate) || config.learning_rate <= 0 || config.learning_rate > .0001 ||
            !Number.isInteger(config.max_seconds) || config.max_seconds < 60 || config.max_seconds > 5400 ||
            !['ppo_frozen_value_v1', 'terminal_return_score_function_v1'].includes(config.objective) ||
            config.learner_variant !== undefined && (config.learner_variant !== 'extended_batch_v1' || config.objective !== 'ppo_frozen_value_v1'))
        throw new Error('invalid bounded policy learning cycle');
}

async function executeRound(config, template, directory, previous, index) {
    const name = `${config.run_name}_r${String(index + 1).padStart(2, '0')}`;
    const manifest = {...template.manifest, inference_seed: config.seed + index};
    for (const member of ['reference', 'actor', 'sidecar', 'executable'])
        manifest[member] = {...manifest[member], path: template.files[member]};
    if (previous) manifest.actor = {path: previous.actor, sha256: previous.actor_sha256};
    const filename = path.join(directory, `${name}_bundle.json`);
    const bytes = JSON.stringify(manifest);
    try { await fs.writeFile(filename, bytes, {flag: 'wx'}); }
    catch (error) {
        if (error.code !== 'EEXIST') throw error;
        if (await fs.readFile(filename, 'utf8') !== bytes) throw new Error('cycle bundle changed');
    }
    const bundle = await loadManifest(filename, createHash('sha256').update(bytes).digest('hex'));
    const collection = {run_name: `${name}_collect`, manifest: filename, manifest_sha256: bundle.sha256,
        games: 6, seed: config.seed + 1000 + index, format: 'gen9randomdoublesbattle', battle_timeout_seconds: 180,
        opponent: index % 2 ? 'self' : 'random'};
    const collectionDirectory = path.join(ROOT, 'matches/runs', collection.run_name);
    const games = await collectGames(collection, bundle, {config: collection, manifest_sha256: bundle.sha256}, collectionDirectory);
    const extended = config.learner_variant === 'extended_batch_v1';
    const learner = {run_name: `${name}_learn`, manifest: filename, manifest_sha256: bundle.sha256,
        sources: games.map(game => ({path: path.join(collectionDirectory, game.file), sha256: game.sha256})),
        record_limit: extended ? 128 : 64, record_order: 'battle_interleaved', minibatch: 8, max_updates: extended ? 16 : 8,
        learning_rate: config.learning_rate, max_abs_log_ratio: .05};
    if (config.objective === 'ppo_frozen_value_v1') Object.assign(learner, {objective: config.objective, ppo_clip_epsilon: .2});
    if (extended) learner.learner_variant = config.learner_variant;
    const data = await prepareRecords(learner, bundle), identity = await diagnosticIdentity(learner, data);
    const output = path.join(directory, `${name}_learn`); await fs.mkdir(output, {recursive: true});
    let state;
    do { state = await runDiagnostic(learner, bundle, data, output, identity); }
    while (!state.progress.guard_stopped && state.progress.cursor < data.rows.length && state.progress.updates < learner.max_updates);
    const pointer = JSON.parse(await fs.readFile(path.join(output, 'current.json'), 'utf8'));
    const actor = path.join(output, pointer.generation, 'actor.chk');
    return {index, actor, actor_sha256: await hashFile(actor), progress: state.progress,
        collection: {opponent: collection.opponent, games: games.length, wins: games.filter(game => game.result === 'win').length,
            losses: games.filter(game => game.result === 'loss').length,
            accepted: games.reduce((sum, game) => sum + game.accepted, 0),
            skipped: games.reduce((sum, game) => sum + game.skipped, 0)},
        selected_records: data.rows.length, optimizer_reset_for_fresh_batch: true,
        recurrent_parameters_frozen: true, critic_frozen: true, targets_frozen: true};
}

async function validateCycleResume(saved, identity) {
    if (!isDeepStrictEqual(saved.identity, identity) || !Array.isArray(saved.rounds) ||
            saved.rounds.length > identity.config.rounds || !Number.isFinite(saved.elapsed_seconds) || saved.elapsed_seconds < 0)
        throw new Error('cycle identity or progress changed');
    for (const [index, savedRound] of saved.rounds.entries()) {
        const {record_sha256, ...body} = savedRound;
        if (savedRound.index !== index || digest(body) !== record_sha256 ||
                await hashFile(savedRound.actor) !== savedRound.actor_sha256) throw new Error('saved cycle round changed');
    }
    return saved;
}

async function runCycle(config, {round = executeRound} = {}) {
    validateCycle(config);
    const template = await loadManifest(path.resolve(ROOT, config.manifest), config.manifest_sha256);
    const directory = path.join(ROOT, 'models/diagnostics', config.run_name);
    await fs.mkdir(directory, {recursive: true});
    const lock = await acquireRunLock(directory);
    try {
        const sources = ['tools/policy_learning_cycle.js', 'tools/action_record_learner.js', 'tools/target_record_collection.js',
            'tools/target_bundle.js', 'tools/target_records.js', 'tools/counterfactual_rollout.js', 'tools/tactical_teacher_smoke.js'];
        const sim = require('../external/pokemon-showdown/dist/sim');
        sim.Teams.getGenerator('gen9randomdoublesbattle');
        const identity = {config, learner_executable: await hashFile(trainerExecutable(config)),
            sources: await sourceIdentity(sources)};
        const filename = path.join(directory, 'cycle.json');
        let report = {identity, diagnostic: 'fresh_batch_frozen_feature_policy_learning', rounds: [],
            elapsed_seconds: 0, training_eligible: false, strength_claim: false, promotion_authorized: false,
            lineage_status: 'legacy baseline inheritance not a newly audited no published sets training lineage',
            historical_confirmed_random_win_rate: .597};
        try {
            const saved = JSON.parse(await fs.readFile(filename, 'utf8'));
            report = await validateCycleResume(saved, identity);
        } catch (error) { if (error.code !== 'ENOENT') throw error; }
        const started = performance.now(), priorSeconds = report.elapsed_seconds;
        while (report.rounds.length < config.rounds) {
            const elapsed = priorSeconds + (performance.now() - started) / 1000;
            const reserve = Math.max(60, ...report.rounds.map(entry => entry.elapsed_seconds * 1.25));
            if (elapsed + reserve >= config.max_seconds) { report.status = 'budget_stopped'; break; }
            const roundStarted = performance.now();
            const result = await round(config, template, directory, report.rounds.at(-1), report.rounds.length);
            const body = {...result, elapsed_seconds: (performance.now() - roundStarted) / 1000};
            report.rounds.push({...body, record_sha256: digest(body)});
            report.elapsed_seconds = priorSeconds + (performance.now() - started) / 1000;
            report.status = report.rounds.length === config.rounds ? 'completed' : 'running';
            await writeJsonAtomic(filename, report);
            console.log(`[policy-cycle] rounds=${report.rounds.length}/${config.rounds} updates=${result.progress.updates} ` +
                `records=${result.selected_records} guard_stopped=${result.progress.guard_stopped} elapsed=${report.elapsed_seconds.toFixed(1)}s`);
            if (!result.progress.updates) { report.status = 'no_accepted_update'; break; }
        }
        await writeJsonAtomic(filename, report);
        return report;
    } finally { await lock.release(); }
}

if (require.main === module) Promise.resolve().then(async () => {
    if (process.argv.length !== 4 || process.argv[2] !== '--config') throw new Error('expected --config file.json');
    return runCycle(JSON.parse(await fs.readFile(path.resolve(process.argv[3]), 'utf8')));
}).catch(error => { console.error(`[policy-cycle] ${error.stack || error.message}`); process.exitCode = 1; });

module.exports = {validateCycle, executeRound, runCycle, validateCycleResume};
