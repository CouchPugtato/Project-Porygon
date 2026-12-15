'use strict';

const fs = require('node:fs/promises');
const path = require('node:path');
const {aggregateGames, hashFile, playGame} = require('./tactical_teacher_smoke');
const {acquireRunLock, createResourceGate, writeJsonAtomic, verifiedChoiceDisclosure} = require('./counterfactual_rollout');
const {publishReplay, verifyReplays} = require('./tactical_demonstrations');
const {summarizeDecisions} = require('./tactical_decision_audit');
const {publishLabels, readLabels, targetFitEligible} = require('./target_learning');
const {targetPolicyTag} = require('./target_context');
const {summarizeTargetAudit} = require('./target_audit');
const ROOT = path.resolve(__dirname, '..');
const OPPONENTS = ['parent', 'random'];
const SUPPORTED_OPPONENTS = [...OPPONENTS, 'pilot', 'sampled'];

function wilson(score, count) {
    if (!count) return null;
    const z2 = 1.959963984540054 ** 2;
    const p = score / count;
    const center = p + z2 / (2 * count);
    const radius = Math.sqrt(z2 * (p * (1 - p) / count + z2 / (4 * count * count)));
    return {low: (center - radius) / (1 + z2 / count), high: (center + radius) / (1 + z2 / count)};
}

function isValid(game, policy = 'strict') {
    return game.status === 'completed' && Array.isArray(game.choice_rejections) &&
        (game.choice_rejections.length === 0 || policy === 'verified_disclosures_v1' &&
            game.choice_rejections.every(verifiedChoiceDisclosure)) &&
        ['win', 'loss', 'draw'].includes(game.result?.result);
}

function summarize(games, opponents = OPPONENTS, policy = 'strict') {
    const validGame = game => isValid(game, policy);
    const results = {};
    for (const opponent of new Set([...opponents, ...games.map(game => game.opponent)])) {
        const records = games.filter(game => game.opponent === opponent);
        const tally = subset => {
            const valid = subset.filter(validGame);
            const wins = valid.filter(game => game.result.result === 'win').length;
            const losses = valid.filter(game => game.result.result === 'loss').length;
            const draws = valid.length - wins - losses;
            return {attempts: subset.length, valid_games: valid.length, invalid_games: subset.length - valid.length,
                wins, losses, draws, score_rate: valid.length ? (wins + draws / 2) / valid.length : null,
                confidence_95: wilson(wins + draws / 2, valid.length)};
        };
        results[opponent] = {...tally(records), sides: Object.fromEntries(['a', 'b'].map(side =>
            [side, tally(records.filter(game => game.teacher_side === side))])),
        coverage: records.some(game => ['neural', 'hybrid'].includes(game.policy_mode)) ? null : aggregateGames(records.filter(validGame)),
        choice_disclosures: records.reduce((sum, game) => sum + (game.choice_rejections?.filter(verifiedChoiceDisclosure).length || 0), 0),
        unverified_choice_rejections: records.reduce((sum, game) => sum +
            (game.choice_rejections?.filter(rejection => !verifiedChoiceDisclosure(rejection)).length || 0), 0),
        choice_rejections: records.reduce((sum, game) => sum + (game.choice_rejections?.length || 0), 0)};
        if (records.some(game => game.target_intervention)) {
            const valid = records.filter(validGame);
            const decisions = valid.reduce((sum, game) => sum + game.target_intervention.target_decisions, 0);
            const changed = valid.reduce((sum, game) => sum + game.target_intervention.retargeted_decisions, 0);
            results[opponent].target_intervention = {decisions, changed, rate: decisions ? changed / decisions : null};
        }
    }
    return results;
}

function nextGame(config, games) {
    const results = summarize(games, config.opponents);
    for (const opponent of config.opponents || OPPONENTS) {
        const sides = results[opponent].sides;
        const pending = ['a', 'b'].filter(side => sides[side].valid_games < config.games_per_side);
        if (!pending.length) continue;
        if (pending.some(side => sides[side].attempts >= config.max_attempts_per_side))
            throw new Error(`${opponent}: exhausted attempts before reaching the valid-game target`);
        pending.sort((a, b) => sides[a].attempts - sides[b].attempts);
        const side = pending[0];
        return {opponent, index: sides[side].attempts * 2 + (side === 'b' ? 1 : 0), teacher_side: side};
    }
    return null;
}

function validateResume(saved, identity, config) {
    if (JSON.stringify(saved.identity) !== JSON.stringify(identity))
        throw new Error('benchmark inputs changed; choose a new run name');
    if (!Array.isArray(saved.games)) throw new Error('saved benchmark has no game records');
    const checked = [];
    for (const game of saved.games) {
        const expected = nextGame(config, checked);
        if (!expected || game.opponent !== expected.opponent || game.index !== expected.index ||
                game.teacher_side !== expected.teacher_side || !['completed', 'failed'].includes(game.status) ||
                !Number.isFinite(game.duration_seconds) || game.duration_seconds < 0)
            throw new Error('saved benchmark records do not match the deterministic schedule');
        if (game.status === 'completed') {
            if (config.target_audit) {
                summarizeTargetAudit([game]);
                if (game.learned_targets?.target_audit !== true || game.target_audit.length !== game.learned_targets.target_decisions ||
                        game.target_audit.filter(d => d.learned_used).length !== game.learned_targets.learned_target_decisions)
                    throw new Error('saved target audit has inconsistent terminal accounting');
            } else if (game.target_audit || game.learned_targets?.target_audit) throw new Error('audited play cannot resume as an unaudited run');
            if (config.target_sidecar && (game.policy_tag !== targetPolicyTag(config) ||
                    !!game.learned_targets?.target_slot_local !== !!config.target_slot_local ||
                    (game.learned_targets?.target_decoder || 'sample') !== (config.target_decoder || 'sample') ||
                    game.learned_targets?.training_eligible !== false ||
                    !Number.isSafeInteger(game.learned_targets.target_decisions) || game.learned_targets.target_decisions <= 0 ||
                    !Number.isSafeInteger(game.learned_targets.learned_target_decisions) || game.learned_targets.learned_target_decisions < 0 ||
                    game.learned_targets.learned_target_decisions > game.learned_targets.target_decisions))
                throw new Error('saved game lacks learned target accounting');
            if (!config.target_sidecar && game.learned_targets) throw new Error('learned targets cannot resume as plain inference');
            if (config.collect_target_labels && (game.policy_tag !== 'target-labels-v1' || (isValid(game) && !game.target_labels)))
                throw new Error('saved game lacks accepted target labels');
            if (!config.collect_target_labels && (game.target_labels || game.policy_tag === 'target-labels-v1'))
                throw new Error('target collection cannot resume as ordinary evaluation');
            if (config.tactical_targets && (game.policy_tag !== 'tactical-targets-v1' ||
                    game.target_intervention?.training_eligible !== false ||
                    !Number.isSafeInteger(game.target_intervention.target_decisions) || game.target_intervention.target_decisions <= 0 ||
                    !Number.isSafeInteger(game.target_intervention.retargeted_decisions) || game.target_intervention.retargeted_decisions < 0 ||
                    game.target_intervention.retargeted_decisions > game.target_intervention.target_decisions))
                throw new Error('saved game lacks target intervention counts');
            if (!config.tactical_targets && game.target_intervention)
                throw new Error('saved target intervention cannot resume as plain inference');
            if (config.decision_audit) summarizeDecisions([game]);
            if ((game.inference_policy || 'sample') !== (config.candidate_inference_policy || 'sample'))
                throw new Error('saved candidate inference policy differs from the configured decoder');
            if (!Array.isArray(game.choice_rejections) || !['win', 'loss', 'draw'].includes(game.result?.result))
                throw new Error('saved completed game has no terminal result or rejection record');
            if ((game.policy_mode === 'neural') !== (config.tactical_teacher === false))
                throw new Error('saved candidate policy mode differs from the configured mode');
            if (config.tactical_teacher !== false) aggregateGames([game]);
            else if (game.coverage !== null) throw new Error('neural evaluation must not contain tactical coverage');
        }
        checked.push(game);
    }
    return checked;
}

async function loadSaved(filename) {
    try { return JSON.parse(await fs.readFile(filename, 'utf8')); }
    catch (error) {
        if (error.code !== 'ENOENT' && !(error instanceof SyntaxError)) throw error;
        try {
            const backup = JSON.parse(await fs.readFile(`${filename}.bak`, 'utf8'));
            console.warn('[tactical-benchmark] recovering the last atomic backup');
            return backup;
        } catch (backupError) {
            if (error.code === 'ENOENT' && backupError.code === 'ENOENT') return null;
            throw error;
        }
    }
}

function validateConfig(config) {
    if (config.target_slot_local !== undefined && (typeof config.target_slot_local !== 'boolean' ||
            (config.target_slot_local && (!config.target_sidecar || !config.context_target_evaluation))))
        throw new Error('slot-local targeting requires contextual evaluation');
    if (config.target_audit !== undefined && (typeof config.target_audit !== 'boolean' ||
            (config.target_audit && (!config.context_target_evaluation || !config.target_sidecar || config.target_decoder !== 'argmax'))))
        throw new Error('passive target audit requires contextual argmax evaluation');
    if (config.target_decoder !== undefined && (!['sample', 'argmax'].includes(config.target_decoder) ||
            !config.target_sidecar || (config.target_decoder === 'argmax' && !config.context_target_evaluation)))
        throw new Error('target decoder requires an explicit sidecar; argmax requires contextual evaluation');
    if (config.context_target_evaluation !== undefined && (typeof config.context_target_evaluation !== 'boolean' ||
            (config.context_target_evaluation && (!config.target_sidecar || config.exploratory_target_evaluation))))
        throw new Error('context target evaluation requires a distinct, explicit context sidecar');
    if (config.target_context_version !== undefined && (config.target_context_version !== 1 || !config.collect_target_labels))
        throw new Error('visible target context requires target-label collection');
    if (config.exploratory_target_evaluation !== undefined && (typeof config.exploratory_target_evaluation !== 'boolean' ||
            (config.exploratory_target_evaluation && !config.target_sidecar)))
        throw new Error('exploratory target evaluation requires an explicit sidecar');
    if (config.target_sidecar !== undefined && (typeof config.target_sidecar !== 'string' || !config.target_sidecar.trim() ||
            config.tactical_teacher !== false || config.tactical_targets || config.collect_target_labels || config.decision_audit ||
            config.collect_demonstrations || (config.candidate_inference_policy || 'sample') !== 'sample'))
        throw new Error('learned target evaluation excludes teacher labels and inference overrides');
    if (config.collect_target_labels !== undefined && (typeof config.collect_target_labels !== 'boolean' ||
            (config.collect_target_labels && (config.tactical_teacher !== false || config.collect_demonstrations ||
                config.tactical_targets || config.decision_audit || (config.candidate_inference_policy || 'sample') !== 'sample'))))
        throw new Error('target collection requires unchanged sampled student play');
    if ((config.collect_demonstrations !== undefined && typeof config.collect_demonstrations !== 'boolean') ||
            (config.tactical_targets !== undefined && typeof config.tactical_targets !== 'boolean') ||
            (config.tactical_targets && (config.tactical_teacher !== false || config.collect_demonstrations ||
                config.decision_audit || (config.candidate_inference_policy || 'sample') !== 'sample')) ||
            (config.decision_audit !== undefined && typeof config.decision_audit !== 'boolean') ||
            (config.decision_audit && (config.tactical_teacher !== false || config.collect_demonstrations)) ||
            (config.candidate_inference_policy !== undefined && !['sample', 'greedy'].includes(config.candidate_inference_policy)) ||
            (config.candidate_inference_policy === 'greedy' && (config.tactical_teacher !== false || config.collect_demonstrations)) ||
            (config.opponents !== undefined && (!Array.isArray(config.opponents) || !config.opponents.length ||
                config.opponents.some(opponent => !SUPPORTED_OPPONENTS.includes(opponent)) ||
                new Set(config.opponents).size !== config.opponents.length)) ||
            (config.opponents?.includes('pilot') &&
                (typeof config.pilot_checkpoint !== 'string' || !config.pilot_checkpoint.trim())) ||
            (config.tactical_teacher !== undefined && typeof config.tactical_teacher !== 'boolean') ||
            (config.candidate_checkpoint !== undefined &&
                (typeof config.candidate_checkpoint !== 'string' || !config.candidate_checkpoint.trim())) ||
            (config.collect_demonstrations && config.tactical_teacher === false) ||
            config.format !== 'gen9randomdoublesbattle' || config.agent_omp_threads !== 1 ||
            !Number.isSafeInteger(config.games_per_side) || config.games_per_side < 1 || config.games_per_side > 1000 ||
            !Number.isSafeInteger(config.max_attempts_per_side) ||
            config.max_attempts_per_side < config.games_per_side || config.max_attempts_per_side > 5 * config.games_per_side ||
            !Number.isSafeInteger(config.seed) || config.seed < 0 ||
            !(config.battle_timeout_seconds > 0 && config.battle_timeout_seconds <= 300) ||
            !(config.max_system_memory_percent > 0 && config.max_system_memory_percent <= 65) ||
            !(config.max_system_cpu_percent > 0 && config.max_system_cpu_percent <= 65) ||
            !(config.resource_check_seconds > 0) || !(config.launch_stagger_ms >= 0))
        throw new Error('benchmark requires bounded valid-game targets, one thread per agent, and resource gates at most 65%');
}

async function main(argv = process.argv.slice(2)) {
    const args = {};
    for (let i = 0; i < argv.length; i += 2) {
        if (!['--run-name', '--config'].includes(argv[i]) || !argv[i + 1])
            throw new Error('usage: node tools/tactical_teacher_benchmark.js --run-name NAME [--config PATH]');
        args[argv[i]] = argv[i + 1];
    }
    const name = args['--run-name'];
    if (!name || !/^[A-Za-z0-9_-]+$/.test(name)) throw new Error('a simple --run-name is required');
    const config = JSON.parse(await fs.readFile(path.resolve(ROOT,
        args['--config'] || 'config/experimental/tactical_teacher_benchmark.json'), 'utf8'));
    validateConfig(config);
    const targetGames = 2 * config.games_per_side * (config.opponents || OPPONENTS).length;
    const sources = ['tools/tactical_teacher_benchmark.js', 'tools/tactical_teacher_smoke.js',
        'tools/counterfactual_rollout.js', 'tools/tactical_demonstrations.js', 'tools/tactical_decision_audit.js', 'tools/target_learning.js', 'tools/target_context.js', 'tools/target_audit.js',
        'external/pokemon-showdown/dist/sim/battle.js',
        'external/pokemon-showdown/dist/sim/battle-stream.js',
        'external/pokemon-showdown/dist/sim/tools/random-player-ai.js'];
    const identity = {config, checkpoint_sha256: await hashFile(path.resolve(ROOT, config.checkpoint)),
        candidate_checkpoint_sha256: await hashFile(path.resolve(ROOT, config.candidate_checkpoint || config.checkpoint)),
        executable_sha256: await hashFile(path.join(ROOT, 'build-fresh/showdown_client.exe')),
        source_sha256: Object.fromEntries(await Promise.all(sources.map(async source =>
            [source, await hashFile(path.join(ROOT, source))])))};
    if (config.opponents?.includes('pilot'))
        identity.pilot_checkpoint_sha256 = await hashFile(path.resolve(ROOT, config.pilot_checkpoint));
    if (config.target_sidecar) {
        const sidecar = path.resolve(ROOT, config.target_sidecar);
        const metadataPath = `${sidecar}.meta.json`, reportPath = path.join(path.dirname(sidecar),
            config.context_target_evaluation ? 'context_export.json' : 'target_fit.json');
        const metadata = JSON.parse(await fs.readFile(metadataPath, 'utf8'));
        const report = JSON.parse(await fs.readFile(reportPath, 'utf8'));
        const eligible = config.context_target_evaluation ? require('./target_context').contextFitEligible(metadata, report) :
            targetFitEligible(metadata, report, config.exploratory_target_evaluation === true);
        if (!eligible || metadata.parent_sha256 !== identity.candidate_checkpoint_sha256 ||
                metadata.sidecar_sha256 !== await hashFile(sidecar) || metadata.fit_report_sha256 !== await hashFile(reportPath))
            throw new Error('learned target sidecar lacks an eligible fit or its parent/artifacts changed');
        identity.target_sidecar = {sha256: metadata.sidecar_sha256, metadata_sha256: await hashFile(metadataPath),
            fit_report_sha256: metadata.fit_report_sha256};
    }
    const directory = path.join(ROOT, 'matches/runs', name);
    await fs.mkdir(directory, {recursive: true});
    const lock = await acquireRunLock(directory);
    try {
        const filename = path.join(directory, `${name}_summary.json`);
        const prior = await loadSaved(filename);
        const games = prior ? validateResume(prior, identity, config) : [];
        if (config.collect_demonstrations) await verifyReplays(directory, games, isValid);
        if (config.collect_target_labels) for (const game of games.filter(isValid)) await readLabels(directory, game.target_labels);
        const gate = createResourceGate({maxSystemMemoryPercent: config.max_system_memory_percent,
            maxSystemCpuPercent: config.max_system_cpu_percent, resourceCheckSeconds: config.resource_check_seconds,
            launchStaggerMilliseconds: config.launch_stagger_ms});
        const sim = require('../external/pokemon-showdown/dist/sim');
        async function publish(status, error = null) {
            const results = summarize(games, config.opponents);
            const valid = Object.values(results).reduce((sum, result) => sum + result.valid_games, 0);
            const elapsed = games.reduce((sum, game) => sum + game.duration_seconds, 0);
            await writeJsonAtomic(filename, {diagnostic: config.target_audit ? 'passive_context_target_audit' : config.collect_demonstrations ?
                'tactical_teacher_demonstration_collection' : config.tactical_teacher === false ?
                    'neural_candidate_strength_benchmark' : 'tactical_teacher_strength_benchmark', run_name: name,
                identity, status, error, training_eligible: false, target_valid_games: targetGames,
                exploratory_target_evaluation: config.exploratory_target_evaluation === true,
                candidate_policy_mode: config.tactical_teacher === false ? 'neural' : 'tactical',
                candidate_inference_policy: config.candidate_inference_policy || 'sample',
                decision_audit: config.decision_audit ? Object.fromEntries(Object.keys(results).map(opponent =>
                    [opponent, summarizeDecisions(games.filter(game => game.opponent === opponent && isValid(game)))])) : null,
                target_audit: config.target_audit ? Object.fromEntries(Object.keys(results).map(opponent =>
                    [opponent, summarizeTargetAudit(games.filter(game => game.opponent === opponent && isValid(game)))])) : null,
                demonstration_purpose: config.collect_demonstrations ? 'supervised_imitation' : null,
                ppo_eligible: false,
                valid_games: valid, elapsed_seconds: elapsed,
                estimated_remaining_seconds: valid ? elapsed / valid * (targetGames - valid) : null,
                demonstration_count: games.filter(game => game.demonstration).length,
                demonstration_turns: games.reduce((sum, game) => sum + (game.demonstration?.decision_turns || 0), 0),
                interval_method: config.collect_demonstrations ? '95% Wilson score; draws count half' :
                    '95% Wilson score; draws count half; paired games are not independent',
                results, games});
        }
        try {
            await publish('in_progress');
            for (let next; (next = nextGame(config, games));) {
                const start = Date.now();
                console.log(`[tactical-benchmark] ${next.opponent} side=${next.teacher_side} ` +
                    `attempt=${Math.floor(next.index / 2) + 1}/${config.max_attempts_per_side}`);
                await gate.waitForLaunch();
                const replay = [];
                const collecting = config.collect_demonstrations || config.collect_target_labels || config.target_audit;
                const battleConfig = collecting && next.opponent === 'random' ?
                    {...config, seed: config.seed + 10000000} : config;
                const game = await playGame(sim, battleConfig, next.index, {opponent: next.opponent,
                    matchedTeams: !collecting,
                    recordTeacher: config.collect_demonstrations ? line => replay.push(line) : null});
                if (config.collect_demonstrations && isValid(game))
                    game.demonstration = await publishReplay(directory, next.opponent, next.index, replay, game);
                if (config.collect_target_labels && isValid(game))
                    game.target_labels = await publishLabels(directory, game, next.opponent, next.index);
                delete game.target_examples;
                games.push({...game, ...next, duration_seconds: (Date.now() - start) / 1000});
                await publish('in_progress');
                const results = summarize(games, config.opponents);
                const valid = Object.values(results).reduce((sum, result) => sum + result.valid_games, 0);
                const elapsed = games.reduce((sum, record) => sum + record.duration_seconds, 0);
                const eta = valid ? `${Math.ceil(elapsed / valid * (targetGames - valid) / 60)} min` : 'unknown';
                console.log(`[tactical-benchmark] valid=${valid}/${targetGames} ` +
                    `invalid=${games.length - valid} elapsed=${Math.ceil(elapsed / 60)} min total_eta=${eta}`);
                if (!isValid(game)) console.error(`[tactical-benchmark] invalid: ` +
                    JSON.stringify({error: game.error, cleanup_error: game.cleanup_error, rejections: game.choice_rejections}));
            }
            await publish('completed');
            console.log(`[tactical-benchmark] completed summary=${filename}`);
        } catch (error) {
            await publish('failed', error.stack || error.message);
            throw error;
        }
    } finally { await lock.release(); }
}

if (require.main === module) main().catch(error => {
    console.error(`[tactical-benchmark] ${error.stack || error.message}`);
    process.exitCode = 1;
});

module.exports = {isValid, loadSaved, nextGame, summarize, validateConfig, validateResume, wilson};
