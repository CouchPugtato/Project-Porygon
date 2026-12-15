'use strict';

const fs = require('node:fs/promises');
const path = require('node:path');
const {performance} = require('node:perf_hooks');
const {isDeepStrictEqual} = require('node:util');
const {createHash} = require('node:crypto');
const {AgentProcess, createResourceGate, acquireRunLock, writeJsonAtomic, verifiedChoiceDisclosure} = require('./counterfactual_rollout');
const {createBattleAgents, playGame, hashFile} = require('./tactical_teacher_smoke');
const {summarize, isValid} = require('./tactical_teacher_benchmark');
const {HybridAgent} = require('./hybrid_agent');
const {plannerSettings} = require('./planner_search');
const {PlannerBeliefs} = require('./planner_beliefs');
const {contextFitEligible} = require('./target_context');
const {jointSettings} = require('./planner_joint_constraints');
const {interventionSettings} = require('./planner_analysis');
const {detachDetails, loadDetails} = require('./hybrid_records');
const {compareCoverage} = require('./belief_coverage_audit');
const {loadManifest} = require('./target_bundle');
const {BundleRecordingAgent} = require('./target_record_collection');

const ROOT = path.resolve(__dirname, '..');
const SOURCES = ['hybrid_benchmark.js', 'hybrid_agent.js', 'hybrid_planner.js', 'planner_beliefs.js',
    'planner_evidence.js', 'planner_recovery.js', 'planner_search.js', 'planner_matrix.js', 'planner_value.js',
    'planner_actions.js', 'opening_world.js', 'opening_actions.js', 'opening_proposals.js', 'belief_state.js',
    'position_simulator.js', 'replacement_actions.js', 'counterfactual_rollout.js', 'tactical_teacher_smoke.js',
    'tactical_teacher_benchmark.js', 'target_context.js', 'planner_joint_constraints.js', 'hypothesis_legality.js',
    'planner_analysis.js', 'hybrid_records.js', 'planner_persistence.js', 'belief_coverage_audit.js', 'planner_mechanics.js',
    'planner_move_completion.js', 'planner_chance.js', 'planner_history.js', 'planner_candidates.js'];

function validateBenchmark(config) {
    if (config.validity_policy !== undefined && !['strict', 'verified_disclosures_v1'].includes(config.validity_policy) ||
            config.stop_on_invalid !== undefined && typeof config.stop_on_invalid !== 'boolean')
        throw new Error('invalid benchmark validity policy');
    if (config.opponents?.includes('confirmed') && !config.target_sidecar)
        throw new Error('confirmed opponent requires the bound targeting sidecar');
    if (config.target_sidecar && (!config.candidate_checkpoint || config.context_target_evaluation !== true ||
            config.target_decoder !== 'argmax' || config.target_slot_local !== true))
        throw new Error('hybrid targeting requires the confirmed student and slot local contextual evaluation mode');
    if (config.format !== 'gen9randomdoublesbattle' || config.agent_omp_threads !== 1 ||
            !Number.isInteger(config.games_per_side) || config.games_per_side < 1 || config.games_per_side > 1000 ||
            !Number.isInteger(config.seed) || config.seed < 1 || config.seed > 2147480000 ||
            !(config.battle_timeout_seconds >= 1 && config.battle_timeout_seconds <= 300) ||
            !(config.max_system_memory_percent > 0 && config.max_system_memory_percent <= 65) ||
            !(config.max_system_cpu_percent > 0 && config.max_system_cpu_percent <= 65) ||
            !Number.isFinite(config.resource_check_seconds) || config.resource_check_seconds < 0.1 ||
            !Number.isFinite(config.launch_stagger_ms) || config.launch_stagger_ms < 0 ||
            !Array.isArray(config.opponents) || !config.opponents.length ||
            config.opponents.some(opponent => !['random', 'parent', 'tactical', 'confirmed'].includes(opponent)) ||
            new Set(config.opponents).size !== config.opponents.length ||
            !Array.isArray(config.profiles) || !config.profiles.length || config.profiles.length > 8 ||
            new Set(config.profiles.map(profile => profile.name)).size !== config.profiles.length)
        throw new Error('invalid bounded balanced hybrid benchmark config');
    for (const profile of config.profiles) {
        if (!/^[a-z0-9_]+$/.test(profile.name) || typeof profile.baseline !== 'boolean') throw new Error('invalid profile');
        if (profile.bundle) {
            if (profile.baseline || Object.keys(profile.bundle).length !== 2 ||
                    typeof profile.bundle.path !== 'string' || !/^[a-f0-9]{64}$/.test(profile.bundle.sha256) ||
                    ['search', 'beliefs', 'reconstruction', 'intervention'].some(key => Object.hasOwn(profile, key)))
                throw new Error('policy bundle profile must be pinned and separate from search');
        }
        plannerSettings({...profile.search, seed: [1, 2, 3, 4]});
        new PlannerBeliefs({...profile.beliefs, seed: [1, 2, 3, 4]});
        if (profile.reconstruction) jointSettings(profile.reconstruction);
        interventionSettings(profile.intervention);
    }
    return config;
}

function schedule(config, smoke = false) {
    const jobs = [];
    for (const profile of smoke ? config.profiles.filter(p => !p.baseline).slice(0, 1) : config.profiles)
        for (const opponent of smoke ? ['random'] : config.opponents)
            for (let index = 0; index < (smoke ? 2 : config.games_per_side * 2); ++index)
                jobs.push({profile: profile.name, opponent, index});
    return jobs;
}

function benchmarkAgents(options, seeds, side, opponent, observe) {
    const nativeOpponent = opponent === 'confirmed' ? 'sampled' : opponent === 'tactical' ? 'parent' : opponent;
    const agents = createBattleAgents(options, seeds, side, nativeOpponent, observe);
    if (opponent === 'confirmed') {
        if (!options.target_sidecar) throw new Error('confirmed opponent requires the bound targeting sidecar');
        agents[1 - side] = createBattleAgents(options, seeds, 1 - side, 'sampled', null)[1 - side];
    }
    if (opponent === 'tactical') agents[1 - side] = new AgentProcess(
        path.resolve(ROOT, options.checkpoint), seeds.inference[1 - side], null, 1, true);
    return agents;
}

async function runLiveGame(sim, config, profile, job, gate) {
    await gate.waitForLaunch();
    let wrapper;
    let policySeed = null;
    const bundle = profile.bundle ? await loadManifest(path.resolve(ROOT, profile.bundle.path), profile.bundle.sha256) : null;
    if (bundle && (bundle.manifest.reference.sha256 !== await hashFile(path.resolve(ROOT, config.candidate_checkpoint)) ||
            bundle.manifest.sidecar.sha256 !== await hashFile(path.resolve(ROOT, config.target_sidecar)) ||
            bundle.manifest.executable.sha256 !== await hashFile(path.join(ROOT, 'build-fresh/showdown_client.exe'))))
        throw new Error('policy comparison must retain reference encoder targeting and executable');
    const started = performance.now();
    const game = await playGame(sim, {...config, tactical_teacher: false, candidate_inference_policy: 'sample'}, job.index,
        {opponent: job.opponent === 'tactical' ? 'parent' : job.opponent === 'confirmed' ? 'sampled' : job.opponent, matchedTeams: true,
            agentFactory: (options, seeds, side, opponent, observe) => {
                const agents = benchmarkAgents(options, seeds, side, job.opponent, observe);
                if (bundle) {
                    policySeed = seeds.inference[side];
                    const manifest = {...bundle.manifest, inference_seed: seeds.inference[side]};
                    const seeded = {...bundle, manifest, sha256: createHash('sha256').update(JSON.stringify(manifest)).digest('hex')};
                    agents[side] = new BundleRecordingAgent(seeded);
                } else if (!profile.baseline) {
                    const seed = [config.seed & 65535, job.index + 1, 11, 12];
                    wrapper = new HybridAgent(agents[side], {seed, beliefs: profile.beliefs, search: profile.search,
                        reconstruction: profile.reconstruction, intervention: profile.intervention}, gate);
                    agents[side] = wrapper;
                }
                return agents;
            }});
    return {...game, opponent: job.opponent, profile: profile.name, policy_mode: bundle || profile.baseline ? 'neural' : 'hybrid',
        policy_bundle: bundle ? {sha256: bundle.sha256, inference_seed: policySeed} : null,
        training_eligible: false, elapsed_seconds: (performance.now() - started) / 1000,
        hybrid_coverage: wrapper ? structuredClone(wrapper.planner.stats) : null,
        battle_analysis: wrapper ? structuredClone(wrapper.analysis) : null,
        first_belief_failure: wrapper ? structuredClone(wrapper.planner.beliefs.firstFailure) : null};
}

function compareProfiles(games, config) {
    return Object.fromEntries(config.profiles.map(profile => {
        const subset = games.filter(game => game.profile === profile.name);
        const decisions = subset.reduce((sum, game) => sum + (game.hybrid_coverage?.decisions || 0), 0);
        const searched = subset.reduce((sum, game) => sum + (game.hybrid_coverage?.searched || 0), 0);
        const fallbacks = subset.reduce((sum, game) => sum + (game.hybrid_coverage?.fallbacks || 0), 0);
        const supported = subset.reduce((sum, game) => sum + (game.hybrid_coverage?.search_completed || 0), 0);
        const searchSeconds = subset.reduce((sum, game) => sum + (game.hybrid_coverage?.search_seconds || 0), 0);
        const seconds = subset.reduce((sum, game) => sum + game.elapsed_seconds, 0);
        const results = summarize(subset, config.opponents, config.validity_policy);
        for (const result of Object.values(results)) {
            // pooled game wilson intervals omitted for shared side swapped teams
            result.confidence_95 = null;
            result.uncertainty_unit = 'matched_team_block';
        }
        return [profile.name, {results, decisions, searched, fallbacks, supported_searches: supported,
            fallback_rate: decisions ? fallbacks / decisions : null,
            supported_search_rate: decisions ? supported / decisions : null,
            seconds_per_decision: decisions ? seconds / decisions : null,
            search_seconds: searchSeconds, search_seconds_per_decision: decisions ? searchSeconds / decisions : null,
            search_rate: decisions ? searched / decisions : null, elapsed_seconds: seconds,
            note: 'matched teams across profiles and sides are dependent observations not independent evidence'}];
    }));
}

function assessBenchmark(games, config) {
    const valid = game => isValid(game, config.validity_policy);
    const baseline = config.profiles.find(profile => profile.baseline)?.name;
    const profiles = {};
    for (const profile of config.profiles.filter(profile => !profile.baseline)) {
        const rows = games.filter(game => game.profile === profile.name);
        const comparison = baseline ? computeComparison(games, baseline, profile.name, 1.96, config.validity_policy) : {};
        const interventions = rows.reduce((sum, game) => sum + (game.hybrid_coverage?.interventions || 0), 0);
        const completed = rows.length === config.opponents.length * config.games_per_side * 2;
        const ample = ['random', 'confirmed'].every(opponent => comparison[opponent]?.matched_team_blocks >= 250);
        const positive = ['random', 'confirmed'].every(opponent => comparison[opponent]?.exploratory_cluster_interval?.low > 0);
        profiles[profile.name] = {interventions, baseline_comparison: comparison,
            all_scheduled_games_valid: completed && rows.every(valid),
            status: !completed ? 'running' : !rows.every(valid) ? 'invalid_games_require_review' :
                !profile.bundle && !interventions ? 'no_policy_interventions' : !ample ? 'insufficient_strength_evidence' :
                !positive ? 'no_clear_gain_over_confirmed_baseline' : 'positive_screen_requires_fresh_confirmation',
            promotion_authorized: false, strength_claim: false};
    }
    return {profiles, minimum_matched_blocks_per_opponent: 250,
        requirement: 'Repeat positive matched comparisons on fresh seeds before claiming improvement.',
        historical_confirmed_random_win_rate: 0.597, historical_original_random_win_rate: 0.439};
}

function computeComparison(games, low = 'pure_low', high = 'pure_high', intervalMultiplier = 1.96, validityPolicy = 'strict') {
    if (!Number.isFinite(intervalMultiplier) || intervalMultiplier <= 0 || intervalMultiplier > 4)
        throw new Error('invalid paired interval multiplier');
    const score = game => game.result.result === 'win' ? 1 : game.result.result === 'draw' ? 0.5 : 0;
    const comparisons = {};
    for (const opponent of new Set(games.map(game => game.opponent))) {
        const pairs = new Map();
        for (const game of games.filter(game => game.opponent === opponent && [low, high].includes(game.profile) && isValid(game, validityPolicy))) {
            const key = Math.floor(game.index / 2);
            if (!pairs.has(key)) pairs.set(key, {});
            pairs.get(key)[`${game.profile}_${game.index % 2}`] = game;
        }
        const blocks = [...pairs.values()].filter(pair => [low, high].every(profile =>
            [0, 1].every(side => pair[`${profile}_${side}`])));
        const deltas = blocks.map(pair => [0, 1].reduce((sum, side) => sum +
            (score(pair[`${high}_${side}`]) - score(pair[`${low}_${side}`])) / 2, 0));
        const mean = deltas.length ? deltas.reduce((a, b) => a + b, 0) / deltas.length : null;
        const error = deltas.length >= 30 ? intervalMultiplier * Math.sqrt(deltas.reduce((sum, value) =>
            sum + (value - mean) ** 2, 0) / (deltas.length - 1) / deltas.length) : null;
        comparisons[opponent] = {low_profile: low, high_profile: high, matched_team_blocks: blocks.length,
            mean_score_delta: mean, exploratory_cluster_interval: error === null ? null :
                {low: mean - error, high: mean + error},
            evidence: error === null ? 'insufficient_paired_blocks' : 'exploratory_not_a_promotion_rule'};
    }
    return comparisons;
}

function parseRuntimeBudget(value) {
    if (value === undefined) return null;
    const seconds = Number(value);
    if (!Number.isInteger(seconds) || seconds < 1 || seconds > 7200)
        throw new Error('benchmark runtime budget must be 1..7200 seconds');
    return seconds;
}

function battleFitsBudget(elapsedSeconds, budgetSeconds, battleTimeoutSeconds) {
    return budgetSeconds === null || elapsedSeconds + battleTimeoutSeconds + 5 < budgetSeconds;
}

function recordHash(game) {
    const {record_hash: ignored, ...record} = game;
    return createHash('sha256').update(JSON.stringify(record)).digest('hex');
}

function validateLiveResume(saved, identity, jobs) {
    if (!isDeepStrictEqual(saved.identity, identity) || !Array.isArray(saved.games) || saved.games.length > jobs.length ||
            saved.games.some((game, i) => game.record_hash !== recordHash(game) ||
                !isDeepStrictEqual({profile: game.profile, opponent: game.opponent, index: game.index}, jobs[i])))
        throw new Error('benchmark resume identity schedule or record integrity changed');
    if (saved.games.some(game => game.status !== 'completed'))
        throw new Error('saved failed game retained use a new run name after diagnosing it');
    if (identity.config?.stop_on_invalid && saved.games.some(game => !isValid(game, identity.config.validity_policy)))
        throw new Error('saved invalid game retained use a new run name after review');
    return saved;
}

async function reuseBaseline(saved, identity, jobs, sourceName, sourceDirectory, directory) {
    if (!/^run_\d+_[a-z0-9_]+$/.test(sourceName)) throw new Error('invalid baseline source run');
    const withoutSources = value => ({...value, sources: {}});
    if (!isDeepStrictEqual(withoutSources(saved.identity), withoutSources(identity)))
        throw new Error('baseline reuse requires identical config checkpoints executable and simulator');
    const changed = [...new Set([...Object.keys(saved.identity.sources), ...Object.keys(identity.sources)])]
        .filter(file => saved.identity.sources[file] !== identity.sources[file]);
    if (changed.some(file => !['hybrid_benchmark.js', 'planner_joint_constraints.js'].includes(file)))
        throw new Error('baseline reuse refused changes outside the reconstruction failure fix');
    const tail = saved.games?.at(-1);
    const completed = tail?.status === 'failed' ? saved.games.slice(0, -1) : saved.games;
    validateLiveResume({...saved, games: completed}, saved.identity, jobs);
    if (tail?.status === 'failed' && (tail.record_hash !== recordHash(tail) ||
            !isDeepStrictEqual({profile: tail.profile, opponent: tail.opponent, index: tail.index}, jobs[completed.length])))
        throw new Error('failed source record integrity or schedule changed');
    const baselines = new Set(identity.config.profiles.filter(profile => profile.baseline).map(profile => profile.name));
    let count = 0;
    while (count < completed.length && baselines.has(completed[count].profile)) ++count;
    if (!count || !completed.slice(0, count).every(isValid))
        throw new Error('source run has no valid contiguous baseline prefix to reuse');
    const games = [];
    for (let i = 0; i < count; ++i) {
        const detailed = await loadDetails(completed[i], sourceDirectory);
        const game = {...await detachDetails(detailed, directory, i),
            reused_from: {run_name: sourceName, record_hash: completed[i].record_hash}};
        game.record_hash = recordHash(game); games.push(game);
    }
    // historical guarded results bound to their original source identity
    // unchanged native baseline play carried into the fixed policy run
    return {identity, status: 'running', games, training_eligible: false, strength_claim: false,
        resumed_from: {run_name: sourceName, source_identity: saved.identity, changed_sources: changed,
            reused_baseline_games: count, guarded_games_not_reused: completed.length - count,
            retained_failed_source_games: tail?.status === 'failed' ? 1 : 0}};
}

async function main(argv) {
    const args = {};
    for (let i = 0; i < argv.length; i += 2) {
        if (!['--run-name', '--config', '--smoke', '--seed', '--joint-reconstruction', '--games-per-side',
            '--reuse-baseline-from', '--max-seconds'].includes(argv[i]) || !argv[i + 1])
            throw new Error('expected named argument pairs');
        args[argv[i]] = argv[i + 1];
    }
    if (!/^run_\d+_[a-z0-9_]+$/.test(args['--run-name'] || '') ||
            args['--smoke'] !== undefined && !['0', '1'].includes(args['--smoke']) ||
            args['--joint-reconstruction'] !== undefined && !['0', '1'].includes(args['--joint-reconstruction']))
        throw new Error('invalid run name or experiment flag');
    const config = JSON.parse(await fs.readFile(path.resolve(ROOT,
        args['--config'] || 'config/experimental/hybrid_benchmark.json'), 'utf8'));
    if (args['--seed'] !== undefined) config.seed = Number(args['--seed']);
    if (args['--games-per-side'] !== undefined) config.games_per_side = Number(args['--games-per-side']);
    if (args['--joint-reconstruction'] !== undefined) for (const profile of config.profiles)
        if (!profile.baseline) profile.reconstruction = args['--joint-reconstruction'] === '1' ?
            {max_nodes: 2048, max_elapsed_ms: 5000, seeds: 16, particles: 2} : null;
    validateBenchmark(config);
    const runtimeBudget = parseRuntimeBudget(args['--max-seconds']);
    const smoke = args['--smoke'] === '1', jobs = schedule(config, smoke);
    if (smoke) config.battle_timeout_seconds = Math.min(30, config.battle_timeout_seconds);
    const directory = path.join(ROOT, 'matches/runs', args['--run-name']);
    const sourceName = args['--reuse-baseline-from'];
    if (sourceName !== undefined && (!/^run_\d+_[a-z0-9_]+$/.test(sourceName) || sourceName === args['--run-name']))
        throw new Error('baseline reuse requires a different valid source run name');
    await fs.mkdir(directory, {recursive: true});
    const lock = await acquireRunLock(directory), filename = path.join(directory, 'benchmark.json');
    const invocationStarted = performance.now();
    const timer = runtimeBudget === null ? null : setTimeout(() => {
        console.error('[hybrid-benchmark] runtime budget exhausted; completed game records retained for resume');
        process.exit(2);
    }, runtimeBudget * 1000);
    try {
        const identity = {config, smoke, ...await baselineIdentity(config), sources: {}};
        const loadedSources = Object.keys(require.cache).filter(file => file.startsWith(__dirname + path.sep))
            .map(file => path.relative(__dirname, file));
        for (const source of new Set([...SOURCES, ...loadedSources]))
            identity.sources[source] = await hashFile(path.join(__dirname, source));
        // environment set generation isolated from observation only planner inputs
        const sim = require('../external/pokemon-showdown/dist/sim');
        sim.Teams.getGenerator(config.format);
        identity.simulator = {};
        for (const file of Object.keys(require.cache).filter(file => file.startsWith(path.join(ROOT, 'external/pokemon-showdown') + path.sep)))
            identity.simulator[path.relative(ROOT, file)] = await hashFile(file);
        let report = {identity, status: 'running', games: [], training_eligible: false, strength_claim: false};
        let saved = null;
        try { saved = JSON.parse(await fs.readFile(filename, 'utf8')); }
        catch (error) { if (error.code !== 'ENOENT') throw error; }
        if (saved) {
            report = validateLiveResume(saved, identity, jobs);
            if (sourceName && report.resumed_from?.run_name !== sourceName)
                throw new Error('saved benchmark has a different baseline reuse source');
            for (const game of report.games) await loadDetails(game, directory);
        } else if (sourceName) {
            const sourceDirectory = path.join(ROOT, 'matches/runs', sourceName);
            const sourceFilename = path.join(sourceDirectory, 'benchmark.json');
            const source = JSON.parse(await fs.readFile(sourceFilename, 'utf8'));
            report = await reuseBaseline(source, identity, jobs, sourceName, sourceDirectory, directory);
            report.resumed_from.source_report_sha256 = await hashFile(sourceFilename);
            await writeJsonAtomic(filename, report);
            console.log(`[hybrid-benchmark] reused ${report.games.length} baseline games; guarded games restart under fixed sources`);
        }
        const gate = createResourceGate({maxSystemMemoryPercent: config.max_system_memory_percent,
            maxSystemCpuPercent: config.max_system_cpu_percent, resourceCheckSeconds: config.resource_check_seconds,
            launchStaggerMilliseconds: config.launch_stagger_ms});
        for (let i = report.games.length; i < jobs.length; ++i) {
            if (!battleFitsBudget((performance.now() - invocationStarted) / 1000, runtimeBudget, config.battle_timeout_seconds)) {
                report.status = 'budget_stopped';
                report.invocation_budget_seconds = runtimeBudget;
                report.invocation_elapsed_seconds = (performance.now() - invocationStarted) / 1000;
                await writeJsonAtomic(filename, report);
                break;
            }
            const job = jobs[i], profile = config.profiles.find(profile => profile.name === job.profile);
            const game = await detachDetails(await runLiveGame(sim, config, profile, job, gate), directory, i);
            game.record_hash = recordHash(game); report.games.push(game);
            report.profiles = compareProfiles(report.games, config);
            report.compute_scaling = computeComparison(report.games, 'pure_low', 'pure_high', 1.96, config.validity_policy);
            report.strategy_comparison = computeComparison(report.games, 'pure_high', 'mixed_high', 1.96, config.validity_policy);
            report.depth_comparison = computeComparison(report.games, 'mixed_high', 'mixed_deep', 1.96, config.validity_policy);
            report.assessment = assessBenchmark(report.games, config);
            report.coverage_comparison = compareCoverage(report.games);
            report.status = game.status !== 'completed' ? 'failed' : report.games.length === jobs.length ? 'completed' : 'running';
            if (config.stop_on_invalid && !isValid(game, config.validity_policy)) report.status = 'invalid_game_stopped';
            if (runtimeBudget !== null) {
                report.invocation_budget_seconds = runtimeBudget;
                report.invocation_elapsed_seconds = (performance.now() - invocationStarted) / 1000;
            }
            report.all_scheduled_games_valid = report.games.length === jobs.length &&
                report.games.every(game => isValid(game, config.validity_policy));
            await writeJsonAtomic(filename, report);
            console.log(`[hybrid-benchmark] games=${i + 1}/${jobs.length} profile=${profile.name} ` +
                `opponent=${job.opponent} status=${game.status} valid=${isValid(game, config.validity_policy)} ` +
                `rejections=${game.choice_rejections?.length || 0} disclosures=${game.choice_rejections?.filter(verifiedChoiceDisclosure).length || 0} ` +
                `elapsed=${game.elapsed_seconds.toFixed(1)}s`);
            if (report.games.at(-1).status !== 'completed') throw new Error(report.games.at(-1).error || 'live hybrid game failed');
            if (report.status === 'invalid_game_stopped') throw new Error('unverified choice rejection retained for review');
        }
        console.log(`[hybrid-benchmark] report=${filename}`);
    } finally { clearTimeout(timer); await lock.release(); }
}

async function candidateIdentity(config, hash = hashFile) {
    const identity = {executable: await hash(path.join(ROOT, 'build-fresh/showdown_client.exe')),
        candidate_checkpoint: await hash(path.resolve(ROOT, config.candidate_checkpoint || config.checkpoint))};
    if (config.target_sidecar) {
        const sidecar = path.resolve(ROOT, config.target_sidecar), metadataPath = `${sidecar}.meta.json`;
        const reportPath = path.join(path.dirname(sidecar), 'context_export.json');
        const metadata = JSON.parse(await fs.readFile(metadataPath, 'utf8'));
        const fitReport = JSON.parse(await fs.readFile(reportPath, 'utf8'));
        identity.target_sidecar = {sha256: await hash(sidecar), metadata_sha256: await hash(metadataPath),
            fit_report_sha256: await hash(reportPath)};
        if (!contextFitEligible(metadata, fitReport) || metadata.parent_sha256 !== identity.candidate_checkpoint ||
                metadata.sidecar_sha256 !== identity.target_sidecar.sha256 ||
                metadata.fit_report_sha256 !== identity.target_sidecar.fit_report_sha256)
            throw new Error('confirmed fallback provenance or evaluation eligibility changed');
    }
    return identity;
}

async function baselineIdentity(config, hash = hashFile) {
    const identity = await candidateIdentity(config, hash);
    const parentUsed = !Array.isArray(config.opponents) || config.opponents.some(opponent => ['parent', 'tactical'].includes(opponent));
    identity.checkpoint = parentUsed ? await hash(path.resolve(ROOT, config.checkpoint)) : null;
    return identity;
}

if (require.main === module) main(process.argv.slice(2)).catch(error => {
    console.error(`[hybrid-benchmark] ${error.stack || error.message}`); process.exitCode = 1;
});

module.exports = {validateBenchmark, schedule, runLiveGame, compareProfiles, computeComparison, recordHash,
    validateLiveResume, benchmarkAgents, assessBenchmark, reuseBaseline, baselineIdentity, candidateIdentity,
    parseRuntimeBudget, battleFitsBudget};
