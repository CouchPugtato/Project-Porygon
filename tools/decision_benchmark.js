'use strict';

const fs = require('node:fs/promises');
const path = require('node:path');
const {createHash} = require('node:crypto');
const {performance} = require('node:perf_hooks');
const {isDeepStrictEqual} = require('node:util');
const {PRNG} = require('../external/pokemon-showdown/dist/sim/prng');
const {decisionCases} = require('./fixtures/decision_quality');
const {capturePosition, restorePosition, playerObservation, advancePosition} = require('./position_simulator');
const {PlannerBeliefs} = require('./planner_beliefs');
const {decisionActions, selectCommands} = require('./planner_actions');
const {searchBeliefWorlds, plannerSettings} = require('./planner_search');
const {analyzeDecision, interventionSettings} = require('./planner_analysis');
const {evaluatePosition} = require('./planner_value');
const {publishExperiment} = require('./position_simulator_experiment');
const {writeJsonAtomic} = require('./counterfactual_rollout');
const {benchmarkAgents, candidateIdentity} = require('./hybrid_benchmark');

const ROOT = path.resolve(__dirname, '..');
const digest = value => createHash('sha256').update(JSON.stringify(value)).digest('hex');

async function nativeReference(view, config, seed, gate) {
    await gate?.waitForLaunch?.();
    const agent = benchmarkAgents({...config, tactical_teacher: false, candidate_inference_policy: 'sample'},
        {inference: [seed, seed + 1]}, 0, 'parent', null)[0];
    let timer;
    try {
        return await Promise.race([(async () => {
            await agent.start();
            const id = `decision-reference-${seed}`;
            agent.send({type: 'battle_start', battle_id: id, format: 'gen9randomdoublesbattle', is_doubles: true});
            for (const [seq, line] of view.log.entries()) agent.send({type: 'event', battle_id: id, seq, line});
            agent.send({type: 'request', battle_id: id, request_id: 1, payload: view.request});
            const action = await agent.nextMessage('action');
            return action.command.replace(/^\/choose\s+/, '');
        })(), new Promise((_, reject) => {
            timer = setTimeout(() => reject(new Error('native reference exceeded ten seconds')), 10000);
        })]);
    } finally { clearTimeout(timer); agent.terminate(); await agent.close(); }
}

async function publicSearch(view, reference, settings, gate, supplied = null) {
    const tracker = new PlannerBeliefs({...settings.beliefs, seed: settings.seed});
    const belief = tracker.update(structuredClone(view));
    const search = belief.supported ? await fixedSearch(view, tracker.worlds, reference, settings.search, gate, supplied) : null;
    return {belief, search};
}

async function fixedSearch(view, worlds, reference, options, gate, supplied = null) {
    const started = performance.now();
    const available = () => performance.now() - started < 20000;
    const bounded = gate ? {waitForCapacity: () => gate.waitForCapacity(available)} : null;
    const result = await searchBeliefWorlds(view, worlds, options, bounded, reference, supplied,
        () => available() ? 0 : 1e12);
    const stopped = !available();
    return {...result, supported: result.supported && !stopped,
        comparison_complete: result.comparison_complete && !stopped,
        actual_elapsed_seconds: (performance.now() - started) / 1000, safety_stopped: stopped};
}

async function scoreCommand(position, side, command, responses, samples, seed, gate) {
    const initial = restorePosition(position, {mode: 'sample', seed: [seed, 1, 2, 3]});
    let baseline, rootTurn;
    try { baseline = evaluatePosition(initial, side, 'material'); rootTurn = initial.turn; }
    finally { initial.destroy(); }
    const opponent = side === 'p1' ? 'p2' : 'p1', values = [];
    let nodes = 0, unfinished = 0;
    for (const [column, response] of responses.entries()) for (let sample = 0; sample < samples; ++sample) {
        await gate?.waitForCapacity?.();
        const chance = [seed, column + 1, sample + 1, 91];
        let next = advancePosition(position, {[side]: command, [opponent]: response}, {mode: 'sample', seed: chance});
        ++nodes;
        // identical observation based continuation rule for all compared commands
        // replacement queues completed before assigning a turn value
        for (let step = 0; !next.ended && next.turn <= rootTurn && step < 6; ++step) {
            const choices = {};
            for (const player of next.pending_sides)
                choices[player] = selectCommands(next.observations[player], 1, new PRNG(chance.join(',')))[0];
            next = advancePosition(next.position, choices, {mode: 'sample', seed: chance}); ++nodes;
        }
        if (!next.ended && next.turn <= rootTurn) { ++unfinished; continue; }
        const battle = restorePosition(next.position, {mode: 'sample', seed: chance});
        try { values.push(battle.ended ? !battle.winner ? 0 : battle.winner === battle.getSide(side).name ? 100 : -100 :
            evaluatePosition(battle, side, 'material') - baseline); }
        finally { battle.destroy(); }
    }
    return {complete: unfinished === 0, samples: values.length, unfinished, nodes, values,
        mean: values.length ? values.reduce((a, b) => a + b, 0) / values.length : null,
        worst: values.length ? Math.min(...values) : null,
        units: 'conditional_one_turn_material_delta_not_win_probability'};
}

async function evaluateCase(entry, config, gate, referenceProvider = nativeReference) {
    const battle = entry.create(), started = performance.now();
    try {
        const view = playerObservation(battle, 'p1'), position = capturePosition(battle, 'fixture');
        const before = digest(position);
        const seed = [config.seed & 65535, entry.split === 'development' ? 1 : 2, 31, 41];
        // reference provider limited to player observations and public configuration
        const reference = await referenceProvider(structuredClone(view), config, config.seed, gate);
        const legal = new Set(decisionActions(view).turns.map(turn => turn.command));
        if (!legal.has(reference) || !legal.has(entry.preferred)) throw new Error('benchmark received an illegal reference or declared probe');
        const settings = {seed, beliefs: config.beliefs, search: {...config.search, seed}};
        const known = await fixedSearch(view, [position], reference, settings.search, gate);
        const observed = await publicSearch(view, reference, settings, gate);
        const pair = [...new Set([entry.reference, entry.preferred])];
        const knownPair = await fixedSearch(view, [position], entry.reference, settings.search, gate, pair);
        const observedPair = await publicSearch(view, entry.reference, settings, gate, pair);
        const analysis = analyzeDecision(view, observed.search, reference, {...config.intervention, allow_override: true});
        const shadow = analyzeDecision(view, observed.search, reference, {...config.intervention, allow_override: false});
        const responses = [entry.response, ...selectCommands(playerObservation(battle, 'p2'), config.evaluation_responses,
            new PRNG(`${config.seed & 65535},1,81,82`))];
        const uniqueResponses = [...new Set(responses)];
        const commands = [...new Set([reference, entry.reference, entry.preferred, known.selected_command,
            observed.search?.selected_command, analysis.selected_command].filter(Boolean))];
        const heldout = {};
        for (const command of commands) heldout[command] = await scoreCommand(position, view.side, command,
            uniqueResponses, config.evaluation_samples, (config.seed + 1000) & 65535, gate);
        const probeReference = await scoreCommand(position, view.side, entry.reference,
            [entry.response], config.evaluation_samples, (config.seed + 2000) & 65535, gate);
        const probePreferred = await scoreCommand(position, view.side, entry.preferred,
            [entry.response], config.evaluation_samples, (config.seed + 2000) & 65535, gate);
        if (digest(capturePosition(battle, 'fixture')) !== before) throw new Error('benchmark mutated its diagnostic control');
        return {id: entry.id, split: entry.split, skill: entry.skill, reference, declared_preferred: entry.preferred,
            known: {search: known, information_mode: 'privileged_fixture_control'},
            observation_only: observed, controlled_pair: {candidate_generation_under_test: false,
                declared_reference: entry.reference, known: knownPair, observed: observedPair},
            probe_check: {reference: probeReference, preferred: probePreferred,
                positive_material_margin: probeReference.complete && probePreferred.complete && probePreferred.mean > probeReference.mean},
            candidate_coverage: {known: known.candidates.some(row => row.command === entry.preferred),
                observed: observed.search?.candidates.some(row => row.command === entry.preferred) || false},
            selective: analysis, shadow, heldout, evaluation_responses: uniqueResponses,
            search_decision_disagreement: !!observed.search?.supported && known.selected_command !== observed.search.selected_command,
            elapsed_seconds: (performance.now() - started) / 1000, training_eligible: false, strength_claim: false};
    } finally { battle.destroy(); }
}

function summarizeDecisions(records) {
    return Object.fromEntries(['development', 'evaluation'].map(split => {
        const rows = records.filter(row => row.split === split);
        const gains = mode => rows.map(row => {
            const command = mode === 'known' ? row.known.search.selected_command :
                mode === 'selective' ? row.selective.selected_command : row.observation_only.search?.selected_command;
            const candidate = row.heldout[command], reference = row.heldout[row.reference];
            return candidate?.complete && reference?.complete ? {id: row.id, delta: candidate.mean - reference.mean} : null;
        }).filter(value => value !== null);
        return [split, {cases: rows.length,
            known_completed: rows.filter(row => row.known.search.comparison_complete).length,
            observation_completed: rows.filter(row => row.observation_only.search?.comparison_complete).length,
            interventions: rows.filter(row => row.selective.intervention).length,
            fallback_cases: rows.filter(row => !row.selective.intervention).length,
            disagreements: rows.filter(row => row.search_decision_disagreement).length,
            supported_probe_expectations: rows.filter(row => row.probe_check.positive_material_margin).length,
            paired_material_deltas: Object.fromEntries(['known', 'observed', 'selective'].map(mode => [mode, gains(mode)])),
            interpretation: 'conditional tactical diagnostics not battle strength or calibrated decision regret'}];
    }));
}

function assessDecisions(records) {
    const comparisons = records.map(row => {
        const reference = row.heldout[row.reference], known = row.heldout[row.known.search.selected_command];
        const observed = row.heldout[row.observation_only.search?.selected_command];
        return {known: known?.complete && reference?.complete ? known.mean - reference.mean : null,
            observed: observed?.complete && reference?.complete ? observed.mean - reference.mean : null};
    });
    const knownLosses = comparisons.filter(row => row.known !== null && row.known < -1e-9).length;
    const observedLosses = comparisons.filter(row => row.observed !== null && row.observed < -1e-9).length;
    return {total_cases: records.length,
        known_compared: comparisons.filter(row => row.known !== null).length,
        observed_compared: comparisons.filter(row => row.observed !== null).length,
        known_better: comparisons.filter(row => row.known > 1e-9).length, known_worse: knownLosses,
        observed_better: comparisons.filter(row => row.observed > 1e-9).length, observed_worse: observedLosses,
        next_investigation: knownLosses ? 'opponent_response_coverage_and_leaf_evaluation' :
            observedLosses ? 'observation_hypotheses_and_guard_coverage' : 'fresh_matched_battle_confirmation',
        larger_strength_run_justified: false, promotion_authorized: false,
        scope: 'sampled_conditional_tactical_checks_without_statistical_strength_claim'};
}

function validateDecisionConfig(config) {
    if (!Number.isInteger(config.seed) || config.seed < 1 || config.seed > 65535 || config.agent_omp_threads !== 1 ||
            !Number.isInteger(config.evaluation_samples) || config.evaluation_samples < 2 || config.evaluation_samples > 16 ||
            !Number.isInteger(config.evaluation_responses) || config.evaluation_responses < 1 || config.evaluation_responses > 8)
        throw new Error('bounded decision benchmark required');
    plannerSettings({...config.search, seed: [config.seed, 1, 2, 3]});
    new PlannerBeliefs({...config.beliefs, seed: [config.seed, 1, 2, 3]});
    interventionSettings(config.intervention);
    return config;
}

function validateProgress(saved, expected, manifest) {
    if (!isDeepStrictEqual(saved.identity, expected.identity) || !isDeepStrictEqual(saved.config, expected.config) ||
            !isDeepStrictEqual(saved.baseline, expected.baseline) || saved.referenceMode !== expected.referenceMode ||
            !isDeepStrictEqual(saved.manifest, manifest) || !Array.isArray(saved.records) || saved.records.length > manifest.length)
        throw new Error('decision benchmark resume identity changed');
    for (const [index, record] of saved.records.entries()) {
        const {record_hash, ...body} = record;
        if (record.id !== manifest[index].id || digest(body) !== record_hash)
            throw new Error('decision benchmark resume record corrupted');
    }
    return saved.records;
}

async function main(argv) {
    const args = {};
    for (let i = 0; i < argv.length; i += 2) {
        if (!['--run-name', '--config', '--reference', '--limit-cases'].includes(argv[i]) || !argv[i + 1]) throw new Error('expected decision benchmark options');
        args[argv[i]] = argv[i + 1];
    }
    const configFile = path.resolve(ROOT, args['--config'] || 'config/experimental/decision_benchmark.json');
    const config = validateDecisionConfig(JSON.parse(await fs.readFile(configFile, 'utf8')));
    const referenceMode = args['--reference'] || 'native';
    if (!['native', 'scripted'].includes(referenceMode)) throw new Error('reference must be native or scripted');
    const limit = Number(args['--limit-cases'] || 12);
    if (!Number.isInteger(limit) || limit < 1 || limit > 12 || config.evaluation_samples < 2 || config.evaluation_samples > 16 ||
            config.evaluation_responses < 1 || config.evaluation_responses > 8) throw new Error('bounded decision benchmark required');
    const baseline = referenceMode === 'native' ? await candidateIdentity(config) : null;
    const cases = decisionCases().slice(0, limit);
    // lazy simulator tables loaded before pinning resumable source identity
    require('../external/pokemon-showdown/package.json');
    const preload = cases[0].create();
    try {
        const tracker = new PlannerBeliefs({...config.beliefs, seed: [config.seed, 1, 31, 41]});
        tracker.update(playerObservation(preload, 'p1'));
    } finally { preload.destroy(); }
    const sources = Object.keys(require.cache).filter(file => file.startsWith(__dirname + path.sep))
        .map(file => path.relative(ROOT, file));
    sources.push(path.relative(ROOT, configFile));
    await publishExperiment(args['--run-name'], async (gate, context) => {
        const manifest = cases.map(({id, split, skill, preferred, reference, response}) => ({id, split, skill, preferred, reference, response}));
        const savedPath = path.join(context.directory, 'progress.json');
        const expected = {identity: context.identity, config, baseline, referenceMode};
        let records = [];
        try { records = validateProgress(JSON.parse(await fs.readFile(savedPath, 'utf8')), expected, manifest); }
        catch (error) { if (error.code !== 'ENOENT') throw error; }
        let failure = null;
        for (const entry of cases.slice(records.length)) {
            const provider = referenceMode === 'native' ? nativeReference : async () => entry.reference;
            try {
                const record = await evaluateCase(entry, config, gate, provider);
                records.push({...record, record_hash: digest(record)});
            }
            catch (error) { failure = `${entry.id}: ${error.stack || error.message}`; break; }
            await writeJsonAtomic(savedPath, {...expected, manifest, records});
            console.log(`[decision-benchmark] cases=${records.length}/${cases.length} split=${entry.split} skill=${entry.skill}`);
        }
        return {diagnostic: 'known_state_and_observation_decisions', passed: !failure && records.length === cases.length,
            failure, records,
            config, baseline_identity: baseline, reference_policy: referenceMode, summary: summarizeDecisions(records),
            assessment: assessDecisions(records),
            benchmark_manifest: manifest,
            units: 'conditional_material_deltas_not_win_rates', calibrated_beliefs: false,
            fixture_scope: 'hand_authored_teams_with_predeclared_stat_variation_not_full_format_generalization',
            promotion_authorized: false, strength_claim: false, training_eligible: false,
            historical_confirmed_random_win_rate: 0.597};
    }, sources);
}

if (require.main === module) main(process.argv.slice(2)).catch(error => {
    console.error(`[decision-benchmark] ${error.stack || error.message}`); process.exitCode = 1;
});

module.exports = {nativeReference, publicSearch, fixedSearch, scoreCommand, evaluateCase, summarizeDecisions,
    assessDecisions, validateDecisionConfig, validateProgress};
