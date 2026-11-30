'use strict';

const fs = require('node:fs/promises');
const path = require('node:path');
const {performance} = require('node:perf_hooks');
const {isDeepStrictEqual} = require('node:util');
const {createHash} = require('node:crypto');
const {PRNG} = require('../external/pokemon-showdown/dist/sim/prng');
const {createHybridFixture} = require('./fixtures/hybrid_cycle');
const {capturePosition, playerObservation, advancePosition} = require('./position_simulator');
const {PlannerBeliefs, nextSeed, choiceFailure} = require('./planner_beliefs');
const {decisionActions} = require('./planner_actions');
const {replayStep} = require('./planner_chance');
const {repairConditionedHistory} = require('./planner_history');
const {PersistentRecovery} = require('./planner_persistence');
const {publishExperiment} = require('./position_simulator_experiment');
const {writeJsonAtomic} = require('./counterfactual_rollout');

function gameHash(game) {
    const {record_hash, ...content} = game;
    return createHash('sha256').update(JSON.stringify(content)).digest('hex');
}

function assessLifetime(games) {
    const models = {};
    for (const name of ['known_build_control', 'observation_only']) {
        const rows = games.map(game => game.models[name]);
        const boundaries = rows.reduce((sum, row) => sum + row.boundaries, 0);
        const verified = rows.reduce((sum, row) => sum + row.verified, 0);
        const evaluated = rows.filter(row => row.evaluated !== false);
        models[name] = {evaluated_games: evaluated.length, boundaries, verified, boundary_coverage: boundaries ? verified / boundaries : 0,
            complete_histories: rows.filter(row => row.complete_history_verified).length,
            complete_history_rate: evaluated.length ? evaluated.filter(row => row.complete_history_verified).length / evaluated.length : 0};
    }
    return {models, enough_games: games.length >= 20,
        known_build_control_ready: games.length >= 20 && games.every(game => game.status === 'completed') &&
            models.known_build_control.boundary_coverage === 1 && models.known_build_control.complete_history_rate === 1,
        capability_satisfied: games.length >= 20 && games.every(game => game.status === 'completed') &&
            models.observation_only.evaluated_games === games.length &&
            models.known_build_control.complete_history_rate === 1 &&
            models.observation_only.boundary_coverage >= 0.9 && models.observation_only.complete_history_rate >= 0.8,
        scope: 'hand authored mechanics fixtures rather than live format coverage or playing strength'};
}

async function auditGame(index, settings, gate) {
    const rng = new PRNG(`${settings.seed & 65535},${index + 1},31,41`);
    const inferenceRng = new PRNG(`${settings.seed & 65535},${index + 1},91,92`);
    const repairRng = {known_build_control: new PRNG(`${settings.seed & 65535},${index + 1},95,96`),
        observation_only: new PRNG(`${settings.seed & 65535},${index + 1},97,98`)};
    const live = createHybridFixture({seed: nextSeed(rng)});
    const side = index % 2 ? 'p2' : 'p1';
    const started = performance.now();
    try {
        const opening = capturePosition(live, 'fixture'), initial = playerObservation(live, side);
        const make = () => new PlannerBeliefs({seed: nextSeed(inferenceRng), particles: settings.particles || 1, max_nodes: 512,
            max_elapsed_ms: settings.update_ms || 250, max_boundaries: 256, condition_chance: true});
        const models = {known_build_control: make(), observation_only: make()};
        models.known_build_control.settings.rebuild = false;
        // hidden fixture state supplied only to the labelled diagnostic control
        // the production proposer receives the same player observations and accepted choices
        models.known_build_control.history = {observations: [initial], own_choices: []};
        models.known_build_control.worlds = [opening];
        models.known_build_control.paths.set(opening.state_json, {opening, steps: []});
        const controlOnly = settings.mode === 'known-build';
        if (!controlOnly) models.observation_only.update(initial);
        const recovery = settings.observation_recovery && !controlOnly ? new PersistentRecovery({
            seed: [settings.seed & 65535, index + 1, 93, 94], persistent: true, mechanics: true, move_completion: true, condition_chance: true,
            build_history: settings.build_history === true,
            candidate_pool: settings.candidate_pool === true, native_budget: settings.native_budget === true,
            candidate_time_slices: settings.candidate_time_slices === true,
            causal_items: settings.causal_items === true,
            guided_damage: settings.guided_damage === true,
            max_boundaries: 128, max_nodes: 8192, max_elapsed_ms: 5000, max_total_ms: 30000,
            max_attempts: 8, seeds: 4, particles: 1}) : null;
        recovery?.remember(models.observation_only);
        const roots = {known_build_control: {opening, steps: []},
            observation_only: models.observation_only.paths.values().next().value};
        const rows = Object.fromEntries(Object.keys(models).map(name => [name, {boundaries: 0, verified: 0,
            complete_history_verified: false, latest_verified_turn: 0, first_failure: null, history_repairs: 0,
            evaluated: name !== 'observation_only' || !controlOnly, repair_nodes: 0, repair_seconds: 0,
            recovery_attempts: 0, recovery_nodes: 0, recovery_seconds: 0, recovery_successes: 0,
            recovery_results: [], filter_nodes: 0, filter_seconds: 0, diversified_worlds: 0,
            peak_particles: 0, max_update_seconds: 0}]));
        let current = opening, views = {p1: playerObservation(live, 'p1'), p2: playerObservation(live, 'p2')};
        let pending = ['p1', 'p2'], ended = false;
        const gameAvailable = () => performance.now() - started < (settings.max_game_seconds || 120) * 1000;
        for (let boundary = 0; boundary < settings.max_boundaries && !ended && gameAvailable(); ++boundary) {
            await gate?.waitForCapacity?.();
            if (!gameAvailable()) break;
            let next, choices;
            for (let attempt = 0; attempt < 16 && !next; ++attempt) {
                choices = {};
                for (const id of pending) {
                    const turns = decisionActions(views[id]).turns;
                    if (!turns.length) throw new Error('fixture has no supported legal decision');
                    choices[id] = turns[rng.random(turns.length)].command;
                }
                try { next = advancePosition(current, choices, {mode: 'sample', seed: nextSeed(rng)}); }
                catch (error) { if (!choiceFailure(error)) throw error; }
            }
            if (!next) throw new Error('fixture action sampling exhausted');
            for (const [name, tracker] of Object.entries(models)) {
                const row = rows[name];
                if (!row.evaluated) continue;
                ++row.boundaries;
                const updateStarted = performance.now();
                let report = tracker.update(next.observations[side], choices[side] ?? null);
                row.filter_nodes += report.nodes || 0;
                row.filter_seconds += (performance.now() - updateStarted) / 1000;
                row.diversified_worlds += report.diversified || 0;
                row.peak_particles = Math.max(row.peak_particles, tracker.worlds.length);
                let repairResult = null;
                if (!report.supported && name === 'observation_only' && recovery && gameAvailable()) {
                    const recovered = await recovery.recover(tracker, next.observations[side], choices[side] ?? null, gate, gameAvailable);
                    if (recovered) {
                        ++row.recovery_attempts; row.recovery_nodes += recovered.nodes; row.recovery_seconds += recovered.seconds;
                        row.recovery_results.push({boundary: boundary + 1, stage: recovered.stage, verified: recovered.verified,
                            nodes: recovered.nodes, seconds: recovered.seconds, matched_boundaries: recovered.matched_boundaries,
                            reasons: recovered.reasons, best_fit: recovered.best_fit || null,
                            fit_native_replays: recovered.fit_native_replays, fit_budget_unit: recovered.fit_budget_unit,
                            candidate_history_reuses: recovered.candidate_history_reuses, candidate_roots: recovered.candidate_roots,
                            candidate_time_yields: recovered.candidate_time_yields,
                            item_conflict_proposals: recovered.item_conflict_proposals,
                            guided_damage_proposals: recovered.guided_damage_proposals,
                            candidate_root_diversity_peak: recovered.candidate_root_diversity_peak,
                            candidate_pool_peak_entries: recovered.candidate_pool_peak_entries,
                            candidate_pool_peak_bytes: recovered.candidate_pool_peak_bytes,
                            search_attempted: recovered.search_attempted, search_attempts: recovered.search_attempts,
                            search_limit_reached: recovered.search_limit_reached});
                        if (recovered.verified) {
                            tracker.worlds = recovered.witnesses.map(witness => witness.position);
                            tracker.paths = new Map(recovered.witnesses.map(witness => [witness.position.state_json,
                                {opening: witness.opening, steps: witness.steps}]));
                            report = {...report, supported: true}; ++row.recovery_successes;
                        }
                    }
                }
                if (!report.supported && roots[name]) {
                    let nodes = 0;
                    const repairStarted = performance.now();
                    const repairNodes = name === 'known_build_control' ? settings.control_repair_nodes || settings.repair_nodes : settings.repair_nodes;
                    const repairMs = name === 'known_build_control' ? settings.control_repair_ms || settings.repair_ms : settings.repair_ms;
                    const repaired = await repairConditionedHistory(roots[name], tracker.history, nextSeed(repairRng[name]),
                        {available: () => gameAvailable() && nodes < (repairNodes || 2048) &&
                            performance.now() - repairStarted < (repairMs || 1500),
                            consume: () => ++nodes, wait: () => gate?.waitForCapacity?.()});
                    repairResult = {reason: repaired.reason, visited: repaired.visited, backtracks: repaired.backtracks,
                        nodes, elapsed_seconds: (performance.now() - repairStarted) / 1000};
                    row.repair_nodes += nodes; row.repair_seconds += repairResult.elapsed_seconds;
                    if (repaired.supported) {
                        tracker.worlds = repaired.witnesses.map(witness => witness.position);
                        tracker.paths = new Map(repaired.witnesses.map(witness => [witness.position.state_json,
                            {opening: witness.opening, steps: witness.steps}]));
                        report = {...report, supported: true}; ++row.history_repairs;
                    }
                }
                row.max_update_seconds = Math.max(row.max_update_seconds, (performance.now() - updateStarted) / 1000);
                if (tracker.worlds.length) {
                    const root = tracker.paths.values().next().value;
                    if (name === 'known_build_control' && root.opening.state_json !== opening.state_json)
                        throw new Error('known build control replaced its fixed opening');
                    roots[name] = root;
                }
                if (name === 'observation_only' && report.supported) recovery?.remember(tracker);
                if (report.supported) { ++row.verified; row.latest_verified_turn = next.turn; }
                else if (!row.first_failure) row.first_failure = {boundary: boundary + 1, turn: next.turn,
                    reason: report.reason, issues: report.issues, rejections: report.rejections,
                    history_repair: repairResult,
                    diagnostic_fixture_trace: name === 'known_build_control' ? tracker.lastFailure?.simulation_trace : undefined};
            }
            current = next.position; views = next.observations; pending = next.pending_sides; ended = next.ended;
        }
        for (const [name, tracker] of Object.entries(models)) {
            const row = rows[name];
            const witness = tracker.paths.get(tracker.worlds[0]?.state_json);
            if (!witness || row.verified !== row.boundaries) continue;
            let position = witness.opening;
            for (const [boundary, step] of witness.steps.entries()) {
                await gate?.waitForCapacity?.();
                const next = replayStep(position, step);
                if (!isDeepStrictEqual(next.observations[side], tracker.history.observations[boundary + 1]))
                    throw new Error('lifetime witness failed independent history replay');
                position = next.position;
            }
            row.complete_history_verified = ended && witness.steps.length === row.boundaries;
        }
        return {index, status: ended ? 'completed' : gameAvailable() ? 'boundary_limit' : 'time_limit', side, models: rows,
            elapsed_seconds: (performance.now() - started) / 1000, training_eligible: false};
    } finally { live.destroy(); }
}

async function main(argv) {
    const args = {};
    for (let index = 0; index < argv.length; index += 2) {
        if (!['--run-name', '--games', '--seed', '--max-boundaries', '--repair-ms', '--repair-nodes', '--mode',
            '--max-game-seconds', '--observation-recovery', '--control-repair-ms', '--control-repair-nodes', '--particles', '--update-ms',
            '--build-history', '--candidate-pool', '--native-budget', '--candidate-time-slices', '--causal-items', '--guided-damage'].includes(argv[index]) || !argv[index + 1])
            throw new Error('expected bounded lifetime audit options');
        args[argv[index]] = argv[index + 1];
    }
    const settings = {games: Number(args['--games'] || 20), seed: Number(args['--seed'] || 38301),
        max_boundaries: Number(args['--max-boundaries'] || 128), repair_ms: Number(args['--repair-ms'] || 1500),
        repair_nodes: Number(args['--repair-nodes'] || 2048), mode: args['--mode'] || 'both',
        max_game_seconds: Number(args['--max-game-seconds'] || 120),
        control_repair_ms: Number(args['--control-repair-ms'] || args['--repair-ms'] || 1500),
        control_repair_nodes: Number(args['--control-repair-nodes'] || args['--repair-nodes'] || 2048),
        particles: Number(args['--particles'] || 1),
        update_ms: Number(args['--update-ms'] || 250),
        observation_recovery: args['--observation-recovery'] === '1', build_history: args['--build-history'] === '1',
        candidate_pool: args['--candidate-pool'] === '1', native_budget: args['--native-budget'] === '1',
        candidate_time_slices: args['--candidate-time-slices'] === '1', causal_items: args['--causal-items'] === '1',
        guided_damage: args['--guided-damage'] === '1'};
    if (!Number.isInteger(settings.games) || settings.games < 1 || settings.games > 200 ||
            !Number.isInteger(settings.seed) || settings.seed < 1 || settings.seed > 2147480000 ||
            !Number.isInteger(settings.max_boundaries) || settings.max_boundaries < 1 || settings.max_boundaries > 128 ||
            !Number.isInteger(settings.repair_ms) || settings.repair_ms < 1 || settings.repair_ms > 10000 ||
            !Number.isInteger(settings.repair_nodes) || settings.repair_nodes < 1 || settings.repair_nodes > 16384 ||
            !Number.isInteger(settings.control_repair_ms) || settings.control_repair_ms < 1 || settings.control_repair_ms > 10000 ||
            !Number.isInteger(settings.control_repair_nodes) || settings.control_repair_nodes < 1 || settings.control_repair_nodes > 16384 ||
            !Number.isInteger(settings.particles) || settings.particles < 1 || settings.particles > 4 ||
            !Number.isInteger(settings.update_ms) || settings.update_ms < 1 || settings.update_ms > 10000 ||
            !Number.isInteger(settings.max_game_seconds) || settings.max_game_seconds < 1 || settings.max_game_seconds > 600 ||
            !['both', 'known-build'].includes(settings.mode) ||
            args['--build-history'] !== undefined && !['0', '1'].includes(args['--build-history']) ||
            args['--candidate-pool'] !== undefined && !['0', '1'].includes(args['--candidate-pool']) ||
            args['--native-budget'] !== undefined && !['0', '1'].includes(args['--native-budget']) ||
            args['--candidate-time-slices'] !== undefined && !['0', '1'].includes(args['--candidate-time-slices']) ||
            args['--causal-items'] !== undefined && !['0', '1'].includes(args['--causal-items']) ||
            args['--guided-damage'] !== undefined && !['0', '1'].includes(args['--guided-damage']) ||
            settings.candidate_time_slices && !settings.candidate_pool ||
            args['--observation-recovery'] !== undefined && !['0', '1'].includes(args['--observation-recovery']))
        throw new Error('bounded lifetime audit settings required');
    const sources = ['tools/belief_lifetime_audit.js', 'tools/planner_beliefs.js', 'tools/belief_state.js',
        'tools/opening_world.js', 'tools/planner_chance.js', 'tools/planner_history.js', 'tools/fixtures/hybrid_cycle.js', 'tools/planner_actions.js',
        'tools/planner_persistence.js', 'tools/planner_joint_constraints.js', 'tools/planner_mechanics.js', 'tools/planner_move_completion.js',
        'tools/planner_candidates.js'];
    return publishExperiment(args['--run-name'], async (gate, context) => {
        const filename = path.join(context.directory, 'progress.json');
        let progress = {settings, identity: context.identity, games: []};
        try {
            const saved = JSON.parse(await fs.readFile(filename, 'utf8'));
            if (!isDeepStrictEqual(saved.settings, settings) || !isDeepStrictEqual(saved.identity, context.identity) ||
                    !Array.isArray(saved.games) || saved.games.length > settings.games ||
                    saved.games.some((game, index) => game.index !== index || game.record_hash !== gameHash(game)))
                throw new Error('incompatible lifetime audit resume');
            progress = saved;
        } catch (error) { if (error.code !== 'ENOENT') throw error; }
        for (let index = progress.games.length; index < settings.games; ++index) {
            const game = await auditGame(index, settings, gate);
            game.record_hash = gameHash(game);
            progress.games.push(game); await writeJsonAtomic(filename, progress);
            console.log(`[belief-lifetime] games=${index + 1}/${settings.games} status=${game.status} ` +
                `known=${game.models.known_build_control.verified}/${game.models.known_build_control.boundaries} ` +
                `proposed=${game.models.observation_only.verified}/${game.models.observation_only.boundaries} ` +
                `elapsed=${game.elapsed_seconds.toFixed(1)}s`);
        }
        return {diagnostic: 'belief_lifetime_fixture_audit', passed: true, settings, games: progress.games,
            assessment: assessLifetime(progress.games), training_eligible: false, strength_claim: false,
            observation_only_evaluated: settings.mode === 'both',
            historical_confirmed_random_win_rate: 0.597, privileged_control_is_not_a_production_proposer: true};
    }, sources);
}

if (require.main === module) main(process.argv.slice(2)).catch(error => {
    console.error(`[belief-lifetime] ${error.stack || error.message}`); process.exitCode = 1;
});

module.exports = {auditGame, assessLifetime, gameHash};
