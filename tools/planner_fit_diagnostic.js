'use strict';

const fs = require('node:fs/promises');
const path = require('node:path');
const {createHash} = require('node:crypto');
const {performance} = require('node:perf_hooks');
const {PRNG} = require('../external/pokemon-showdown/dist/sim/prng');
const {createHybridFixture} = require('./fixtures/hybrid_cycle');
const {capturePosition, advancePosition, playerObservation} = require('./position_simulator');
const {constructReplayOpening} = require('./opening_world');
const {decisionActions} = require('./planner_actions');
const {nextSeed, choiceFailure} = require('./planner_beliefs');
const {fitJointTransition} = require('./planner_joint_constraints');
const {publishExperiment} = require('./position_simulator_experiment');
const {writeJsonAtomic} = require('./counterfactual_rollout');

const SEED = [425, 1, 2, 3];
const hash = value => createHash('sha256').update(JSON.stringify(value)).digest('hex');

function itemFixture(item) {
    const fixture = held => createHybridFixture({changeTeams: teams => {
        [teams[1][0], teams[1][2]] = [teams[1][2], teams[1][0]];
        teams[1][0].ability = 'Cute Charm'; teams[1][0].item = held;
    }});
    const actual = fixture(''), hypothesis = fixture(item);
    try {
        const position = capturePosition(hypothesis, 'fixture'), before = playerObservation(actual, 'p1');
        const choices = {p1: 'move 4, move 2', p2: 'move 1 1, move 3'};
        const expected = advancePosition(capturePosition(actual, 'fixture'), choices, {mode: 'sample', seed: SEED}).observations.p1;
        return {name: `unobserved_${item.toLowerCase().replaceAll(' ', '_')}`,
            scope: 'single hidden item error with other fixture parameters compatible',
            failure: {opening_position: position,
                history: {observations: [before, expected], own_choices: [choices.p1]},
                simulation_trace: {position, choices: {p1: choices.p1}, expected, seed: SEED}}};
    } finally { actual.destroy(); hypothesis.destroy(); }
}

function observationFixture(index, boundaries) {
    const rng = new PRNG(`40201,${index + 1},31,41`);
    const live = createHybridFixture({seed: nextSeed(rng)});
    const side = index % 2 ? 'p2' : 'p1';
    try {
        let position = capturePosition(live, 'fixture'), pending = ['p1', 'p2'];
        let views = {p1: playerObservation(live, 'p1'), p2: playerObservation(live, 'p2')};
        const observations = [playerObservation(live, side)], ownChoices = [];
        for (let boundary = 0; boundary < boundaries; ++boundary) {
            let next, choices;
            for (let attempt = 0; attempt < 16 && !next; ++attempt) {
                choices = {};
                for (const player of pending) {
                    const moves = decisionActions(views[player]).turns;
                    choices[player] = moves[rng.random(moves.length)].command;
                }
                try { next = advancePosition(position, choices, {mode: 'sample', seed: nextSeed(rng)}); }
                catch (error) { if (!choiceFailure(error)) throw error; }
            }
            if (!next) throw new Error('fixed diagnostic could not generate a legal transition');
            observations.push(next.observations[side]); ownChoices.push(choices[side] ?? null);
            position = next.position; pending = next.pending_sides; views = next.observations;
        }
        // hypothetical opening built only from the player views rather than the fixture roster
        const proposed = constructReplayOpening(observations[0], observations.at(-1),
            {seed: [425, index + 1, 93, 94], chance_seed: SEED, attempts: 8});
        if (!proposed.supported) throw new Error(`fixed diagnostic opening unsupported for case ${index}`);
        const choices = ownChoices.at(-1) === null ? {} : {[side]: ownChoices.at(-1)};
        return {name: `observation_case_${index}_boundary_${boundaries}`, scope: 'observation generated opening with multiple hidden errors',
            failure: {opening_position: proposed.position, history: {observations, own_choices: ownChoices},
                simulation_trace: {position: proposed.position, choices, expected: observations.at(-1), seed: SEED}}};
    } finally { live.destroy(); }
}

function outcomeIdentity(report) {
    const positionIdentity = position => {
        const state = JSON.parse(position.state_json);
        // native display timestamps excluded from diagnostic comparisons only
        // battle state and native verification left untouched
        if (Array.isArray(state.log)) state.log = state.log.map(line => line.startsWith('|t:|') ? '|t:|' : line);
        return hash({...position, state_json: JSON.stringify(state)});
    };
    return hash({supported: report.supported, reason: report.reason, verified: report.validation_gate_passed,
        matched_boundaries: report.matched_boundaries, best_loss: report.best_loss,
        native_replays: report.native_replays, proposals: report.proposals, mismatch: report.best_mismatch,
        witnesses: report.witnesses?.map(witness => ({opening: positionIdentity(witness.opening),
            steps: witness.steps, position: positionIdentity(witness.position)}))});
}

async function fixedWorkFit(failure, {nativeReplays = 64, causalItems = false, guidedDamage = false, safetyMilliseconds = 20000} = {},
    gate = null, now = () => performance.now()) {
    if (!Number.isInteger(nativeReplays) || nativeReplays < 1 || nativeReplays > 8192 ||
            !Number.isFinite(safetyMilliseconds) || safetyMilliseconds < 1 || safetyMilliseconds > 60000)
        throw new Error('bounded fixed work diagnostic settings required');
    const original = hash(failure), started = now();
    let stopped = false;
    const available = () => { if (now() - started >= safetyMilliseconds) stopped = true; return !stopped; };
    const guardedGate = gate ? {waitForCapacity: () => gate.waitForCapacity(available)} : null;
    const report = await fitJointTransition(failure, guardedGate, {mechanics: true, condition_chance: true,
        native_budget: true, causal_items: causalItems, guided_damage: guidedDamage, candidate_pool: true, build_history: true,
        persistent: true, max_nodes: nativeReplays, max_elapsed_ms: 60000, max_boundaries: 128, seeds: 1},
    available, () => 0);
    const elapsed = now() - started;
    if (hash(failure) !== original) throw new Error('fixed work diagnostic mutated its frozen input');
    if (report.native_replays > nativeReplays) throw new Error('fixed work diagnostic exceeded its native replay ceiling');
    const inconclusive = stopped || elapsed >= safetyMilliseconds;
    return {status: inconclusive ? 'inconclusive_safety_stop' : 'completed',
        input_sha256: original, outcome_sha256: outcomeIdentity(report), verified: !inconclusive && report.validation_gate_passed === true,
        matched_boundaries: report.matched_boundaries || 0, best_loss: report.best_loss ?? null,
        native_replays: report.native_replays || 0, item_proposals: report.item_conflict_proposals || 0,
        damage_proposals: report.guided_damage_proposals || 0,
        mismatch: report.best_mismatch || null, elapsed_seconds: elapsed / 1000};
}

async function main(argv) {
    const args = {};
    for (let index = 0; index < argv.length; index += 2) {
        if (!['--run-name', '--cases', '--max-native-replays', '--repeats', '--safety-seconds', '--proposal-mode'].includes(argv[index]) || !argv[index + 1])
            throw new Error('expected fixed fit diagnostic options');
        args[argv[index]] = argv[index + 1];
    }
    const nativeReplays = Number(args['--max-native-replays'] || 64), repeats = Number(args['--repeats'] || 2);
    const safetyMilliseconds = Number(args['--safety-seconds'] || 20) * 1000;
    const mode = args['--proposal-mode'] || 'items';
    if (!['items', 'damage'].includes(mode)) throw new Error('proposal mode must be items or damage');
    const proposalName = mode === 'items' ? 'causal_items' : 'guided_damage';
    if (!Number.isInteger(repeats) || repeats < 2 || repeats > 4) throw new Error('diagnostic repeats must be between two and four');
    const sources = Object.keys(require.cache).filter(file => file.startsWith(__dirname + path.sep))
        .map(file => path.relative(path.resolve(__dirname, '..'), file));
    if (args['--cases']) sources.push(path.relative(path.resolve(__dirname, '..'), path.resolve(args['--cases'])));
    await publishExperiment(args['--run-name'], async (gate, context) => {
        let cases;
        if (args['--cases']) {
            if ((await fs.stat(args['--cases'])).size > 16 * 1024 ** 2) throw new Error('frozen case file exceeds diagnostic limit');
            const saved = JSON.parse(await fs.readFile(args['--cases'], 'utf8'));
            if (saved.version !== 1) throw new Error('unsupported frozen case version');
            cases = saved.cases;
        } else cases = [itemFixture('Toxic Orb'), itemFixture('Flame Orb'), itemFixture('Black Sludge'),
            observationFixture(4, 4), observationFixture(17, 1)];
        if (!Array.isArray(cases) || !cases.length || cases.length > 32 || Buffer.byteLength(JSON.stringify(cases)) > 16 * 1024 ** 2)
            throw new Error('bounded frozen cases required');
        await writeJsonAtomic(path.join(context.directory, 'cases.json'), {version: 1, cases});
        const results = [];
        for (const entry of cases) {
            const variants = {};
            for (const enabled of [false, true]) {
                const trials = [];
                for (let repeat = 0; repeat < repeats; ++repeat) {
                    await gate.waitForCapacity();
                    trials.push(await fixedWorkFit(entry.failure, {nativeReplays,
                        causalItems: mode === 'items' ? enabled : true, guidedDamage: mode === 'damage' && enabled,
                        safetyMilliseconds}, gate));
                }
                const completed = trials.every(trial => trial.status === 'completed');
                variants[enabled ? proposalName : 'baseline'] = {trials,
                    reproducible: completed && new Set(trials.map(trial => trial.outcome_sha256)).size === 1};
            }
            results.push({name: entry.name, scope: entry.scope, variants});
            await writeJsonAtomic(path.join(context.directory, 'progress.json'), {nativeReplays, repeats, results});
            console.log(`[fixed-fit] cases=${results.length}/${cases.length} case=${entry.name} ` +
                `baseline=${variants.baseline.trials[0].verified} ${proposalName}=${variants[proposalName].trials[0].verified}`);
        }
        const reproducible = results.every(row => Object.values(row.variants).every(v => v.reproducible));
        const summary = Object.fromEntries(['baseline', proposalName].map(name => [name, {
            verified_cases: results.filter(row => row.variants[name].reproducible && row.variants[name].trials[0].verified).length,
            native_replays_first_trials: results.reduce((sum, row) => sum + row.variants[name].trials[0].native_replays, 0)}]));
        return {diagnostic: 'fixed_native_work_fit', passed: reproducible, reproducible, summary,
            frozen_cases_sha256: hash(cases),
            native_replay_ceiling: nativeReplays, repeats, results, safety_milliseconds: safetyMilliseconds,
            safety_stops_are_inconclusive: true, proposal_mode: mode,
            causal_items_enabled_in_both_variants: mode === 'damage',
            candidate_quality_scope: mode === 'items' ? 'unobserved item effect conflicts' : 'damage guided stat proposals',
            failure: reproducible ? null : 'a trial was not repeatable or hit the safety watchdog',
            training_eligible: false, strength_claim: false, historical_confirmed_random_win_rate: 0.597};
    }, sources);
}

if (require.main === module) main(process.argv.slice(2)).catch(error => {
    console.error(`[fixed-fit] ${error.stack || error.message}`); process.exitCode = 1;
});

module.exports = {itemFixture, observationFixture, outcomeIdentity, fixedWorkFit};
