'use strict';

const {isDeepStrictEqual} = require('node:util');
const {performance} = require('node:perf_hooks');
const {Dex} = require('../external/pokemon-showdown/dist/sim/dex');
const {PRNG} = require('../external/pokemon-showdown/dist/sim/prng');
const {restorePosition, advancePosition, playerObservation} = require('./position_simulator');
const {constructReplayOpening} = require('./opening_world');
const {nextSeed, choiceFailure, observedResponses, queuedEvidence} = require('./planner_beliefs');
const {observeBeliefs, sampleRevealedSets} = require('./belief_state');
const {mismatchEvidence} = require('./planner_evidence');
const {UnsupportedPlannerRequest} = require('./planner_actions');
const {diagnoseRolls, redirectAlternatives, itemConflictAlternatives, damageInvestmentHints, mechanicalAlternatives, investmentRanges} = require('./planner_mechanics');
const {conditionTransition, replayStep} = require('./planner_chance');
const {moveCompletions} = require('./planner_move_completion');
const {repairConditionedHistory} = require('./planner_history');
const {CandidatePool} = require('./planner_candidates');

function projectionDifferences(actual, expected, path = '', output = []) {
    if (output.length >= 16 || isDeepStrictEqual(actual, expected)) return output;
    if (!actual || !expected || typeof actual !== 'object' || typeof expected !== 'object') {
        output.push({path, actual, expected}); return output;
    }
    for (const key of new Set([...Object.keys(actual), ...Object.keys(expected)]))
        projectionDifferences(actual[key], expected[key], `${path}/${key}`, output);
    return output;
}

function damageVariables(before, after) {
    const opponent = before.side === 'p1' ? 'p2' : 'p1', variables = new Map();
    const add = (ident, stat) => {
        if (ident?.startsWith(opponent)) {
            const key = ident.replace(/^(p[12])[ab]: /, '$1: ');
            variables.set(`${key}/${stat}`, {key, stat});
        }
    };
    let actor = null, move = null;
    for (const line of after.log.slice(before.log.length)) {
        const parts = line.split('|');
        if (parts[1] === 'move') { actor = parts[2]; move = Dex.moves.get(parts[3]); }
        if (parts[1] === '-damage' && parts.includes('[from] Recoil')) add(parts[2], 'hp');
        if (parts[1] !== '-damage' || !move || !['Physical', 'Special'].includes(move.category) ||
                parts.length !== 4 || move.damage || move.damageCallback || move.overrideOffensiveStat ||
                move.overrideDefensiveStat || move.overrideOffensivePokemon || move.overrideDefensivePokemon) continue;
        add(actor, move.category === 'Physical' ? 'atk' : 'spa');
        add(parts[2], 'hp');
        add(parts[2], move.category === 'Physical' ? 'def' : 'spd');
    }
    // observed order motivates speed proposals without assuming equal move priority
    // the native queue still resolves abilities items ties and mid turn effects
    for (const line of after.log.slice(before.log.length)) {
        const parts = line.split('|');
        if (parts[1] === 'move') add(parts[2], 'spe');
    }
    return [...variables.values()];
}

function withInvestment(sets, {key, stat}, effective) {
    const proposal = structuredClone(sets), mon = proposal.find(entry => entry.key === key)?.set;
    if (!mon) throw new Error('joint constraint refers to a missing hypothetical pokemon');
    mon.ivs[stat] = Math.min(31, effective);
    mon.evs[stat] = Math.max(0, effective - 31) * 4;
    if (Object.values(mon.evs).reduce((sum, value) => sum + value, 0) > 508) return null;
    if (Object.values(mon.evs).every(value => value === 0)) mon.evs[stat] = 1;
    return proposal;
}

function jointStatAnchors(sets, variables) {
    if (!variables.length) return [];
    const keys = new Set(variables.map(variable => variable.key));
    const stats = ['hp', 'atk', 'def', 'spa', 'spd', 'spe'];
    const proposals = [];
    // explore the zero effort boundary and a balanced point inside the legal effort simplex
    // neutral nature removes coupled stat modifiers without claiming a probable hidden build
    for (const effort of [0, Math.floor(508 / stats.length / 4) * 4]) {
        const proposal = structuredClone(sets);
        for (const entry of proposal.filter(entry => keys.has(entry.key))) {
            entry.set.ivs = Object.fromEntries(stats.map(stat => [stat, 31]));
            entry.set.evs = Object.fromEntries(stats.map(stat => [stat, effort]));
            if (!effort) entry.set.evs.hp = 1;
            entry.set.nature = 'Hardy';
        }
        if (!isDeepStrictEqual(proposal, sets)) proposals.push(proposal);
    }
    return proposals;
}

function damageFocus(before, actual, expected) {
    let moveLine = null, damageLine = null;
    for (let index = before.log.length; index < expected.log.length; ++index) {
        const line = expected.log[index], parts = line.split('|');
        if (parts[1] === 'move') { moveLine = line; damageLine = null; }
        if (line === actual.log[index]) {
            if (parts[1] === '-damage') damageLine = line;
            continue;
        }
        const simulated = actual.log[index]?.split('|');
        if (parts[1] === '-heal' && simulated?.[1] === '-heal' && parts[2] === simulated[2] &&
                isDeepStrictEqual(parts.slice(4), simulated.slice(4))) {
            const variables = [];
            const opponent = before.side === 'p1' ? 'p2' : 'p1';
            if (parts[2]?.startsWith(opponent))
                variables.push({key: parts[2].replace(/^(p[12])[ab]: /, '$1: '), stat: 'hp'});
            // capped drain can expose hidden victim health after identical knockout logs
            // the healing source and preceding hit must belong to the same move
            if (parts.includes('[from] drain') && moveLine?.split('|')[2] === parts[2] && damageLine &&
                    parts.includes(`[of] ${damageLine.split('|')[2]}`))
                variables.push(...damageVariables({...before, log: []}, {log: [moveLine, damageLine]})
                    .filter(variable => variable.stat !== 'spe'));
            return [...new Map(variables.map(variable => [`${variable.key}/${variable.stat}`, variable])).values()];
        }
        // focus only an aligned ordinary hit rather than a missing event or an order change
        if (parts[1] !== '-damage' || simulated?.[1] !== '-damage' ||
                parts[2] !== simulated[2] || parts.length !== 4 || simulated.length !== 4 || !moveLine) return [];
        return damageVariables({...before, log: []}, {log: [moveLine, line]})
            .filter(variable => variable.stat !== 'spe');
    }
    return [];
}

function orderFocus(before, actual, expected) {
    const opponent = before.side === 'p1' ? 'p2' : 'p1';
    for (let index = before.log.length; index < expected.log.length; ++index) {
        if (expected.log[index] === actual.log[index]) continue;
        const events = [expected.log[index], actual.log[index]].map(line => line?.split('|'));
        if (events.some(parts => !['move', 'cant', '-curestatus'].includes(parts?.[1]) ||
                !/^p[12][ab]: /.test(parts[2] || '')) || events[0][2] === events[1][2]) return [];
        // an order conflict motivates speed proposals but never a hard speed constraint
        // priority ties abilities and status timing still resolved by native replay
        return [...new Set(events.map(parts => parts[2]).filter(ident => ident.startsWith(opponent)))]
            .map(ident => ({key: ident.replace(/^(p[12])[ab]: /, '$1: '), stat: 'spe'}));
    }
    return [];
}

function jointDamageRelations(observations) {
    const opponent = observations[0].side === 'p1' ? 'p2' : 'p1', relations = new Map();
    for (const [index, view] of observations.slice(1).entries()) {
        let actor = null, move = null;
        for (const line of view.log.slice(observations[index].log.length)) {
            const parts = line.split('|');
            if (parts[1] === 'move') { actor = parts[2]; move = Dex.moves.get(parts[3]); }
            if (parts[1] !== '-damage' || parts.length !== 4 || !actor?.startsWith(opponent) ||
                    !parts[2]?.startsWith(opponent) || !move || !['Physical', 'Special'].includes(move.category) ||
                    move.damage || move.damageCallback || move.overrideOffensiveStat || move.overrideDefensiveStat ||
                    move.overrideOffensivePokemon || move.overrideDefensivePokemon) continue;
            const relation = {attacker: actor.replace(/^(p[12])[ab]: /, '$1: '),
                defender: parts[2].replace(/^(p[12])[ab]: /, '$1: '),
                offense: move.category === 'Physical' ? 'atk' : 'spa', defense: move.category === 'Physical' ? 'def' : 'spd'};
            if (relation.attacker !== relation.defender) relations.set(JSON.stringify(relation), relation);
        }
    }
    return [...relations.values()];
}

function coupledInvestments(sets, relations) {
    const proposals = [], seen = new Set();
    const effective = (set, stat) => set.ivs[stat] + Math.floor(set.evs[stat] / 4);
    for (const relation of relations) {
        const actor = sets.find(entry => entry.key === relation.attacker)?.set;
        const target = sets.find(entry => entry.key === relation.defender)?.set;
        if (!actor || !target) continue;
        const center = effective(actor, relation.offense);
        const raw = (set, stat, value) => (2 * Dex.species.get(set.species).baseStats[stat] + value) *
            (set.level || 100) / 100 + (stat === 'hp' ? (set.level || 100) + 10 : 5);
        const values = [...new Set([center - 16, center + 16, center - 32, center + 32, 0, 31, 63, 94])];
        for (const value of values.filter(value => value >= 0 && value <= 94 && value !== center)) {
            const ratio = raw(actor, relation.offense, value) / raw(actor, relation.offense, center);
            // preserve an earlier hidden damage ratio while changing the attacker hypothesis
            // approximate proposals only with every whole history checked by native mechanics
            for (const mode of ['defense', 'health', 'both']) for (const offset of [-2, 0, 2]) {
                let proposal = withInvestment(sets, {key: relation.attacker, stat: relation.offense}, value);
                for (const stat of [relation.defense, 'hp']) {
                    if (mode === 'defense' && stat === 'hp' || mode === 'health' && stat !== 'hp') continue;
                    const old = effective(target, stat), scale = mode === 'both' ? Math.sqrt(ratio) : ratio;
                    const desired = Math.round(old + (raw(target, stat, old) * (scale - 1)) * 100 / (target.level || 100)) + offset;
                    proposal = proposal && withInvestment(proposal, {key: relation.defender, stat}, Math.max(0, Math.min(94, desired)));
                }
                if (!proposal) continue;
                const key = JSON.stringify(proposal);
                if (seen.has(key)) continue;
                seen.add(key); proposals.push(proposal);
                if (proposals.length >= 128) return proposals;
            }
        }
    }
    return proposals;
}

function transitionLoss(actual, expected, start) {
    if (isDeepStrictEqual(actual, expected)) return 0;
    // event alignment guides proposals without changing the acceptance comparison
    // separate health occurrence counters retain repeated hits and healing on the same target
    const events = view => {
        const counts = new Map(), result = new Map();
        for (const line of view.log.slice(start)) {
            const parts = line.split('|');
            const key = ['-damage', '-heal'].includes(parts[1]) ?
                [...parts.slice(0, 3), ...parts.slice(4)].join('|') : line;
            const count = counts.get(key) || 0; counts.set(key, count + 1);
            result.set(`${key}/${count}`, line);
        }
        return result;
    };
    const a = events(actual), b = events(expected);
    let loss = 0;
    const order = view => view.log.slice(start).filter(line => line.startsWith('|move|'))
        .map(line => line.split('|').slice(2, 4).join('|'));
    const actualOrder = order(actual), expectedOrder = order(expected);
    for (let i = 0; i < expectedOrder.length; ++i)
        if (actualOrder[i] !== expectedOrder[i]) loss += 25;
    for (const key of new Set([...a.keys(), ...b.keys()])) {
        if (!a.has(key) || !b.has(key)) { loss += 100; continue; }
        if (a.get(key) === b.get(key)) continue;
        const health = line => {
            const condition = line.split('|')[3], match = /^(\d+)\/(\d+)/.exec(condition);
            return match ? Number(match[1]) / Number(match[2]) * 100 : condition === '0 fnt' ? 0 : null;
        };
        const ahp = health(a.get(key)), bhp = health(b.get(key));
        loss += ahp === null || bhp === null ? 100 : Math.abs(ahp - bhp);
    }
    // exact log order and private request equality remain mandatory even at a numeric optimum
    return Math.max(0.001, loss);
}

function needsHistorySearch(diagnostic, lastBoundary) {
    if (!diagnostic) return false;
    if (diagnostic.boundary < lastBoundary || diagnostic.prior.phase === 'switch') return true;
    let index = diagnostic.start;
    while (index < diagnostic.expected.log.length && diagnostic.actual.log[index] === diagnostic.expected.log[index]) ++index;
    const events = [diagnostic.expected.log[index], diagnostic.actual.log[index]].map(line => line?.split('|'));
    // earlier hidden durations and capped healing can distinguish otherwise identical prefixes
    // ordinary current damage conflicts stay with the cheaper build and roll search
    return events.some(parts => ['cant', '-curestatus'].includes(parts?.[1]) ||
        parts?.[1] === '-heal' && parts.includes('[from] drain'));
}

function jointSettings(options = {}) {
    const settings = {max_nodes: 2048, max_elapsed_ms: 5000, seeds: 16, particles: 1,
        max_boundaries: 8, max_attempts: 3, max_total_ms: 10000, persistent: false, mechanics: false,
        move_completion: false, condition_chance: false, build_history: false, candidate_pool: false,
        native_budget: false, candidate_time_slices: false, causal_items: false, guided_damage: false, seed: [351, 1, 2, 3], ...options};
    if (Object.keys(settings).some(key => !['max_nodes', 'max_elapsed_ms', 'seeds', 'particles', 'seed',
        'max_boundaries', 'max_attempts', 'max_total_ms', 'persistent', 'mechanics', 'move_completion', 'condition_chance', 'build_history',
        'candidate_pool', 'native_budget', 'candidate_time_slices', 'causal_items', 'guided_damage'].includes(key)) ||
            typeof settings.persistent !== 'boolean' || typeof settings.mechanics !== 'boolean' ||
            typeof settings.move_completion !== 'boolean' || settings.move_completion && !settings.persistent ||
            typeof settings.condition_chance !== 'boolean' ||
            typeof settings.build_history !== 'boolean' || settings.build_history && !settings.condition_chance ||
            typeof settings.candidate_pool !== 'boolean' || settings.candidate_pool && (!settings.condition_chance || !settings.mechanics) ||
            typeof settings.native_budget !== 'boolean' ||
            typeof settings.candidate_time_slices !== 'boolean' || settings.candidate_time_slices && !settings.candidate_pool ||
            typeof settings.causal_items !== 'boolean' || settings.causal_items && !settings.mechanics ||
            typeof settings.guided_damage !== 'boolean' || settings.guided_damage && (!settings.mechanics || !settings.condition_chance) ||
            !Number.isInteger(settings.max_nodes) || settings.max_nodes < 1 || settings.max_nodes > 8192 ||
            !Number.isInteger(settings.max_elapsed_ms) || settings.max_elapsed_ms < 1 || settings.max_elapsed_ms > 60000 ||
            !Number.isInteger(settings.seeds) || settings.seeds < 1 || settings.seeds > 64 ||
            !Number.isInteger(settings.particles) || settings.particles < 1 || settings.particles > 4 ||
            !Number.isInteger(settings.max_boundaries) || settings.max_boundaries < 2 || settings.max_boundaries > 128 ||
            !Number.isInteger(settings.max_attempts) || settings.max_attempts < 1 || settings.max_attempts > 8 ||
            !Number.isInteger(settings.max_total_ms) || settings.max_total_ms < 1 || settings.max_total_ms > 30000 ||
            !Array.isArray(settings.seed) || settings.seed.length !== 4 ||
            settings.seed.some(n => !Number.isInteger(n) || n < 0 || n > 65535))
        throw new Error('bounded joint transition settings required');
    return settings;
}

async function fitJointTransition(failure, gate, options = {}, externallyAvailable = () => true,
    clock = () => performance.now()) {
    const settings = jointSettings(options);
    const trace = failure.simulation_trace, before = failure.history.observations[0];
    const {observations, own_choices: ownChoices} = failure.history;
    if (!trace || observations.length < 2 || observations.length > settings.max_boundaries || before.turn !== 1)
        return {supported: false, reason: 'bounded_opening_history_required'};
    if (!isDeepStrictEqual(trace.expected, observations.at(-1)) || ownChoices.length !== observations.length - 1 ||
            ownChoices.at(-1) !== (trace.choices[before.side] ?? null))
        throw new Error('joint reconstruction must replay the recorded player boundary and accepted choice');
    if (ownChoices.some(choice => choice !== null && typeof choice !== 'string'))
        return {supported: false, reason: 'rejected_choice_history_requires_disclosure_replay'};
    const variables = [...new Map(observations.slice(1).flatMap((view, i) => damageVariables(observations[i], view))
        .map(variable => [`${variable.key}/${variable.stat}`, variable])).values()];
    const relations = jointDamageRelations(observations);
    if (!variables.length || variables.length > 24) return {supported: false, reason: 'bounded_ordinary_damage_variables_required'};
    const source = failure.opening_position || trace.position;
    const branch = restorePosition(source, {mode: 'sample', seed: trace.seed});
    const opponent = before.side === 'p1' ? 'p2' : 'p1';
    let original;
    try {
        if (!isDeepStrictEqual(playerObservation(branch, before.side), before))
            throw new Error('joint reconstruction parent differs from the recorded initial observation');
        original = branch.getSide(opponent).pokemon.map(mon => ({key: mon.fullname, set: structuredClone(mon.set)}));
    }
    finally { branch.destroy(); }
    const facts = observeBeliefs(trace.expected);
    const missing = facts.opponent.pokemon.filter(known => !original.some(entry => entry.key === known.key));
    if (missing.length) {
        // replace only never revealed reserve proposals at the opening
        // replay of the entire history must validate the newly proposed roster
        const completion = sampleRevealedSets({...facts, opponent: {...facts.opponent, pokemon: missing,
            unrevealed_count: 0}}, {seed: settings.seed, samples: 1, attempts_per_set: 32});
        const sampled = completion.particles[0]?.sets;
        if (!sampled) return {supported: false, reason: 'new_reserve_legal_completion_failed'};
        for (const known of missing) {
            const index = original.findIndex(entry => !facts.opponent.pokemon.some(mon => mon.key === entry.key));
            if (index < 0) return {supported: false, reason: 'new_reserve_exceeds_opening_roster'};
            original[index] = sampled.find(entry => entry.key === known.key);
        }
    }
    // share slot preserving completion with local repair so retained commands stay meaningful
    const completed = moveCompletions(original, facts);
    if (completed.supported) original = completed.proposals[0];
    else if (completed.reason !== 'no_new_move_completion_required')
        return {supported: false, reason: completed.reason};
    const started = clock(), rng = new PRNG(settings.seed.join(','));
    const report = {supported: true, settings, variables, proposals: 0, startup_matches: 0,
        native_replays: 0, seed_attempts: 0, best_loss: null, exact_transition_matches: 0,
        independently_verified: false, validation_gate_passed: false, witness: null, witnesses: [],
        calibrated: false, training_eligible: false, strength_claim: false};
    report.history_boundaries = observations.length;
    const openings = new Map(), prefixes = new Map();
    let openingBytes = 0, prefixBytes = 0;
    const fixedPrefix = observations.slice(1, -1).every((_, i) => failure.replay_steps?.[i]?.seed);
    report.opening_cache_hits = 0; report.prefix_cache_hits = 0;
    let best = null;
    const beam = [], exactSets = [];
    report.roll_diagnostics = [];
    report.mechanical_proposals = 0;
    report.coupled_proposals = 0;
    report.focused_proposals = 0;
    report.focused_speed_proposals = 0;
    report.focused_ability_proposals = 0;
    report.joint_anchor_proposals = 0;
    report.joint_anchor_improvements = 0;
    report.build_history_searches = 0;
    report.build_history_nodes = 0;
    report.build_history_improvements = 0;
    report.build_history_matches = 0;
    report.candidate_history_reuses = 0;
    report.candidate_roots = 0;
    report.candidate_time_yields = 0;
    report.item_conflict_proposals = 0;
    report.guided_damage_proposals = 0;
    report.candidate_attempts = [];
    const visitedRoots = new Set();
    const pool = settings.candidate_pool ? new CandidatePool() : null;
    const historyNodeLimit = Math.min(512, Math.floor(settings.max_nodes / 4));
    const originalKey = JSON.stringify(original);
    let attemptStart = 0, attemptLimit = settings.max_nodes;
    let attemptDeadline = started + settings.max_elapsed_ms, attemptRecord = null;
    const work = () => settings.native_budget ? report.native_replays : report.proposals;
    const globallyAvailable = () => externallyAvailable() && work() < settings.max_nodes && clock() - started < settings.max_elapsed_ms;
    const available = () => globallyAvailable() && (!pool || work() - attemptStart < attemptLimit) &&
        (!settings.candidate_time_slices || clock() < attemptDeadline);
    const finishAttempt = () => {
        if (!attemptRecord) return;
        const finished = clock();
        const yielded = settings.candidate_time_slices && finished >= attemptDeadline && globallyAvailable();
        if (yielded) ++report.candidate_time_yields;
        report.candidate_attempts.push({...attemptRecord, native_replays: report.native_replays - attemptRecord.native_start,
            elapsed_ms: finished - attemptRecord.started,
            time_slice_exhausted: settings.candidate_time_slices && finished >= attemptDeadline,
            yielded_to_remaining_budget: yielded});
        attemptRecord = null;
    };
    async function evaluate(sets, seed, conditioningBudget = null, parent = null) {
        if (!available()) return null;
        if (report.proposals % 16 === 0) await (gate?.waitForCapacity?.() ?? gate?.waitForLaunch?.());
        if (!available()) return null;
        ++report.proposals;
        const key = JSON.stringify(sets);
        const hint = pool && (parent || pool.choose(sets));
        const preferredSteps = hint ? hint.steps.slice(0, hint.matched_boundaries) : failure.replay_steps;
        if (hint?.matched_boundaries) ++report.candidate_history_reuses;
        let opening = settings.persistent && openings.get(key);
        if (opening) ++report.opening_cache_hits;
        else {
            opening = constructReplayOpening(before, trace.expected, {seed: nextSeed(rng),
                chance_seed: nextSeed(rng), attempts: 1, proposal_sets: sets});
            const bytes = opening.supported ? Buffer.byteLength(opening.position.state_json) + Buffer.byteLength(key) : 0;
            if (settings.persistent && opening.supported && openingBytes + bytes <= 1024 ** 2) {
                openings.set(key, opening); openingBytes += bytes;
            }
        }
        if (!opening.supported) return null;
        ++report.startup_matches;
        let next, position = opening.position, loss = 0, mismatch = null, diagnostic = null, conditioningNodes = 0;
        const steps = [];
        const prefixKey = `${report.seed_attempts}/${key}/${hint ? JSON.stringify(preferredSteps) : ''}`;
        const cached = settings.persistent && fixedPrefix && prefixes.get(prefixKey);
        if (cached) {
            position = cached.position; steps.push(...cached.steps); ++report.prefix_cache_hits;
        }
        for (let i = steps.length + 1; i < observations.length; ++i) {
            if (settings.native_budget && !available()) return null;
            const prior = observations[i - 1], expected = observations[i];
            const sampledSeed = i === observations.length - 1 ? seed : preferredSteps?.[i - 1]?.seed || seed;
            const battle = restorePosition(position, {mode: 'sample', seed: sampledSeed});
            let choices;
            try {
                const responses = observedResponses(battle, prior, expected, queuedEvidence(observations, i - 1));
                if (!responses.length) return null;
                const preferred = i === observations.length - 1 ?
                    trace.choices[opponent] ?? preferredSteps?.[i - 1]?.choices?.[opponent] :
                    preferredSteps?.[i - 1]?.choices?.[opponent];
                const response = responses.includes(preferred) ? preferred : responses[report.seed_attempts % responses.length];
                choices = {};
                if (ownChoices[i - 1] !== null) choices[before.side] = ownChoices[i - 1];
                if (response !== null) choices[opponent] = response;
            } catch (error) {
                if (!(error instanceof UnsupportedPlannerRequest)) throw error;
                report.unsupported_opponent_requests = (report.unsupported_opponent_requests || 0) + 1;
                return null;
            } finally { battle.destroy(); }
            let priorStep = {seed: sampledSeed, choices};
            if (i < observations.length - 1 && preferredSteps?.[i - 1]?.chance_model)
                priorStep = {...preferredSteps[i - 1], choices};
            try { ++report.native_replays; next = replayStep(position, priorStep); }
            catch (error) {
                if (choiceFailure(error)) return null;
                if (!/chance tape/.test(error.message)) throw error;
                if (settings.native_budget && !available()) return null;
                priorStep = {seed: sampledSeed, choices};
                ++report.native_replays;
                next = advancePosition(position, choices, {mode: 'sample', seed: sampledSeed});
            }
            loss = transitionLoss(next.observations[before.side], expected, prior.log.length);
            let step = priorStep;
            if (loss && settings.condition_chance && available() &&
                    (conditioningBudget === null || conditioningNodes < conditioningBudget)) {
                let conditionedNodes = 0;
                const conditioned = conditionTransition(position, choices, sampledSeed, expected,
                    {available: () => available() && conditionedNodes < 256 &&
                        (conditioningBudget === null || conditioningNodes < conditioningBudget),
                        consume: () => { ++conditionedNodes; ++conditioningNodes; ++report.proposals; ++report.native_replays; }});
                if (conditioned.supported) {
                    step = conditioned.step; next = {position: conditioned.position}; loss = 0;
                } else if (conditioned.candidate) {
                    next = conditioned.candidate;
                    loss = Math.max(0.001, transitionLoss(next.observations[before.side], expected, prior.log.length));
                }
            }
            steps.push(step);
            if (loss !== 0) {
                loss += (observations.length - 1 - i) * 10000;
                mismatch = {actual: next.observations[before.side], expected, boundary: i};
                diagnostic = {position, choices, seed: sampledSeed, expected, actual: next.observations[before.side], boundary: i,
                    prior, start: prior.log.length}; break;
            }
            position = next.position;
            if (settings.persistent && fixedPrefix && i === observations.length - 2 && !prefixes.has(prefixKey)) {
                // only unchanged builds and fixed earlier native draws share a verified prefix
                // final acceptance still replays the complete witness independently
                const bytes = Buffer.byteLength(position.state_json) + Buffer.byteLength(prefixKey);
                if (prefixBytes + bytes <= 2 * 1024 ** 2) {
                    prefixes.set(prefixKey, {position, steps: [...steps]}); prefixBytes += bytes;
                }
            }
        }
        if (loss && settings.build_history && observations.length > 2 && key !== originalKey &&
                needsHistorySearch(diagnostic, observations.length - 1) &&
                report.build_history_searches < 4 && report.build_history_nodes < historyNodeLimit && available()) {
            ++report.build_history_searches;
            const priorLoss = loss;
            let localNodes = 0;
            const localLimit = Math.min(256, Math.max(64, observations.length * 8));
            const repaired = await repairConditionedHistory({opening: opening.position, steps: [...steps]}, failure.history, seed,
                {available: () => available() && localNodes < localLimit && report.build_history_nodes < historyNodeLimit,
                    consume: () => { ++localNodes; ++report.build_history_nodes; ++report.proposals; ++report.native_replays; },
                    wait: () => gate?.waitForCapacity?.() ?? gate?.waitForLaunch?.(),
                    onMismatch: failed => {
                        const prior = observations[failed.boundary - 1];
                        const trialLoss = transitionLoss(failed.actual, failed.expected, prior.log.length) +
                            (observations.length - 1 - failed.boundary) * 10000;
                        if (trialLoss >= loss) return;
                        loss = trialLoss;
                        mismatch = {actual: failed.actual, expected: failed.expected, boundary: failed.boundary};
                        diagnostic = {...failed, prior, start: prior.log.length};
                        // only the matching prefix retained for another native replay
                        steps.splice(0, steps.length, ...failed.steps);
                    }});
            if (repaired.supported) {
                steps.splice(0, steps.length, ...repaired.witnesses[0].steps);
                loss = 0; mismatch = null; diagnostic = null;
                ++report.build_history_matches;
            }
            if (loss < priorLoss) ++report.build_history_improvements;
        }
        const candidate = {sets, seed, position: opening.position, loss, steps, diagnostic,
            matched_boundaries: mismatch ? mismatch.boundary - 1 : observations.length - 1};
        if (pool) pool.retain(candidate);
        if (!pool && settings.mechanics && !beam.some(entry => isDeepStrictEqual(entry.sets, sets))) {
            beam.push(candidate); beam.sort((a, b) => a.loss - b.loss); beam.length = Math.min(4, beam.length);
        }
        if (!best || loss < best.loss) {
            best = candidate; report.best_loss = loss;
            report.matched_boundaries = mismatch ? mismatch.boundary - 1 : observations.length - 1;
            report.best_mismatch = mismatch ? mismatchEvidence(mismatch.actual, mismatch.expected) : {kind: 'matched', distance: 0};
            report.best_projection_differences = mismatch ? projectionDifferences(mismatch.actual, mismatch.expected) : [];
        }
        if (loss === 0) {
            // verify from the untouched opening with the ordinary native adapter again
            let verified;
            position = opening.position;
            for (const [i, step] of steps.entries()) {
                // complete matches verified against the remaining total budget
                // a candidate slice cannot discard an otherwise affordable proof
                if ((settings.native_budget || settings.candidate_time_slices) && !globallyAvailable()) return candidate;
                ++report.native_replays;
                verified = replayStep(position, step);
                if (!isDeepStrictEqual(verified.observations[before.side], observations[i + 1]))
                    throw new Error('joint constraint witness failed independent native replay');
                position = verified.position;
            }
            ++report.exact_transition_matches; report.independently_verified = true;
            exactSets.push(structuredClone(sets));
            const witness = {opening: opening.position, seed, choices: steps.at(-1).choices, steps,
                expected: trace.expected, position: verified.position,
                native_seed_witness: !steps.some(step => step.chance_model)};
            if (!report.witness) report.witness = witness;
            if (!report.witnesses.some(saved => saved.position.state_json === witness.position.state_json))
                report.witnesses.push(witness);
        }
        return candidate;
    }
    const complete = () => report.witnesses.length >= settings.particles;
    const focusFor = candidate => {
        if (!candidate.diagnostic) return [];
        const {prior, actual, expected} = candidate.diagnostic;
        const order = orderFocus(prior, actual, expected);
        return order.length ? order : damageFocus(prior, actual, expected);
    };
    const roots = () => pool ? pool.entries : beam;
    for (let attempt = 0; attempt < settings.seeds && globallyAvailable() && !complete(); ++attempt) {
        finishAttempt();
        const attemptStarted = clock();
        // unused time carried forward within the unchanged total deadline
        // later candidates reserved a share even when native work is slow
        const remainingTime = Math.max(0, started + settings.max_elapsed_ms - attemptStarted);
        const timeAllowance = settings.candidate_time_slices ? remainingTime / (settings.seeds - attempt) : remainingTime;
        attemptDeadline = attemptStarted + timeAllowance;
        attemptStart = work();
        attemptLimit = Math.max(1, Math.floor((settings.max_nodes - attemptStart) / (settings.seeds - attempt)));
        ++report.seed_attempts;
        const root = pool && attempt ? pool.entries[(attempt - 1) % pool.entries.length] : best;
        if (root && pool) { ++report.candidate_roots; visitedRoots.add(root.key); }
        if (pool) attemptRecord = {attempt: attempt + 1, started: attemptStarted,
            native_start: report.native_replays, time_allowance_ms: timeAllowance,
            root_key: root?.key || null, matching_prefix: root?.matched_boundaries || 0};
        let seed = trace.seed;
        if (attempt) seed = pool && root ? root.seed : nextSeed(rng);
        let current = await evaluate(root?.sets || original, seed, null, root);
        if (!current) continue;
        if (settings.mechanics && !settings.condition_chance && !complete() && attempt === 0 && current.diagnostic) {
            const diagnostic = current.diagnostic;
            const result = await diagnoseRolls(diagnostic.position, diagnostic.choices, diagnostic.seed,
                diagnostic.expected, {available,
                    consume: () => { ++report.proposals; ++report.native_replays; },
                    wait: () => gate?.waitForCapacity?.() ?? gate?.waitForLaunch?.()},
                (actual, expected) => transitionLoss(actual, expected, diagnostic.start));
            report.roll_diagnostics.push(result);
            // even a conditional roll match needs an ordinary independently seeded full replay
            for (let trial = 0; trial < (result.status === 'conditional_legal_roll_match' ? 32 : 8) &&
                available() && !complete(); ++trial) await evaluate(current.sets, nextSeed(rng));
        }
        if (attempt === 0 && !settings.condition_chance && observations.length > 2 && !complete()) {
            // retain verified prefix draws while searching new chance outcomes at this boundary
            // this avoids spending an entire stat grid on an incompatible critical or protection draw
            report.chance_trials = 0;
            for (let trial = 0; trial < 32 && available() && !complete(); ++trial) {
                ++report.chance_trials;
                await evaluate(current.sets, nextSeed(rng));
            }
            if (best && best.loss < current.loss) { current = best; seed = best.seed; }
        }
        if (settings.mechanics && available() && !complete()) {
            if (settings.causal_items && current.diagnostic) {
                const {prior, actual, expected} = current.diagnostic;
                for (const proposal of itemConflictAlternatives(current.sets, facts, prior, actual, expected)) {
                    if (!available() || complete()) break;
                    ++report.item_conflict_proposals;
                    const candidate = await evaluate(proposal, seed, null, current);
                    if (candidate && candidate.loss < current.loss) current = candidate;
                }
            }
            if (settings.condition_chance && current.diagnostic) {
                const {prior, actual, expected} = current.diagnostic;
                for (const proposal of jointStatAnchors(current.sets, damageFocus(prior, actual, expected))) {
                    if (!available() || complete()) break;
                    ++report.joint_anchor_proposals;
                    // joint probes share the existing budget and cap their own conditional replay work
                    const candidate = await evaluate(proposal, seed, 64, current);
                    if (candidate && candidate.loss < current.loss) {
                        current = candidate; ++report.joint_anchor_improvements;
                        if (available() && !complete()) {
                            const refined = await evaluate(current.sets, seed, null, current);
                            if (refined && refined.loss < current.loss) current = refined;
                        }
                    }
                }
            }
            let focusedTrials = 0;
            for (let round = 0; settings.condition_chance && current.diagnostic && round < 3 &&
                available() && !complete() && focusedTrials < 32; ++round) {
                const previous = current;
                const {prior, actual, expected} = current.diagnostic;
                for (const proposal of redirectAlternatives(current.sets, facts, prior, actual, expected)) {
                    if (!available() || complete() || focusedTrials >= 32) break;
                    ++focusedTrials; ++report.focused_ability_proposals;
                    const candidate = await evaluate(proposal, seed, null, current);
                    if (candidate && candidate.loss < current.loss) { current = candidate; break; }
                }
                if (current !== previous) continue;
                const focused = focusFor(current), focusKey = JSON.stringify(focused);
                const changedFocus = () => JSON.stringify(focusFor(current)) !== focusKey;
                if (settings.guided_damage) {
                    const diagnostic = current.diagnostic;
                    const hints = damageInvestmentHints(current.sets, focused,
                        diagnostic.prior, diagnostic.actual, diagnostic.expected);
                    for (const variable of hints) {
                        for (const value of variable.values) {
                            if (!available() || complete() || focusedTrials >= 32) break;
                            const proposal = withInvestment(current.sets, variable, value);
                            if (!proposal) continue;
                            ++focusedTrials; ++report.guided_damage_proposals;
                            const candidate = await evaluate(proposal, seed, 16, current);
                            if (candidate && candidate.loss < current.loss) current = candidate;
                            if (changedFocus()) break;
                        }
                        if (changedFocus()) break;
                    }
                    if (changedFocus()) continue;
                }
                // reassess the first conflict after an improvement exposes another mechanism
                // nearby stat proposals still require an exact whole history replay
                for (const variable of focused) {
                    const mon = current.sets.find(entry => entry.key === variable.key)?.set;
                    if (!mon) continue;
                    const center = mon.ivs[variable.stat] + Math.floor(mon.evs[variable.stat] / 4);
                    const values = variable.stat === 'spe' ?
                        [0, 31, 63, 94, center - 16, center + 16, center - 1, center + 1] :
                        [center - 1, center + 1, center - 2, center + 2,
                            center - 4, center + 4, center - 8, center + 8, 0, 31, 63, 94];
                    for (const value of new Set(values)) {
                        if (!available() || complete() || focusedTrials >= 32) break;
                        if (value < 0 || value > 94 || value === center) continue;
                        const proposal = withInvestment(current.sets, variable, value);
                        if (!proposal) continue;
                        ++focusedTrials;
                        if (variable.stat === 'spe') ++report.focused_speed_proposals;
                        else ++report.focused_proposals;
                        const candidate = await evaluate(proposal, seed, null, current);
                        if (candidate && candidate.loss < current.loss) current = candidate;
                        if (changedFocus()) break;
                    }
                    if (changedFocus()) break;
                }
                if (current === previous) break;
            }
            for (const proposal of coupledInvestments(current.sets, relations)) {
                if (!available() || complete()) break;
                ++report.coupled_proposals;
                const candidate = await evaluate(proposal, seed, null, current);
                if (candidate && candidate.loss < current.loss) current = candidate;
            }
            const speedFirst = report.best_mismatch?.kind === 'move_or_speed_order_mismatch';
            const alternatives = mechanicalAlternatives(current.sets, facts, variables, speedFirst);
            for (const proposal of alternatives) {
                if (!available() || complete()) break;
                ++report.mechanical_proposals;
                const candidate = await evaluate(proposal, seed, null, current);
                if (candidate && candidate.loss < current.loss) current = candidate;
            }
            // native replay evaluates speed priority weather boosts and item interactions together
            // no raw speed inequality is used to exclude a legal build
            if (speedFirst) for (const variable of variables.filter(variable => variable.stat === 'spe')) {
                for (const value of [0, 31, 63, 94]) for (const root of [...roots()]) {
                    if (!available() || complete()) break;
                    const proposal = withInvestment(root.sets, variable, value);
                    if (!proposal) continue;
                    const candidate = await evaluate(proposal, seed, null, root);
                    if (candidate && candidate.loss < current.loss) current = candidate;
                }
            }
            // retain alternate joint solutions across hits rather than one coordinate optimum
            // all boundaries participate in the native loss and every exact solution is replayed again
            for (const root of [...roots()]) for (const hp of variables.filter(variable => variable.stat === 'hp')) {
                const related = variables.filter(variable => variable.key === hp.key && variable.stat !== 'hp' && variable.stat !== 'spe');
                for (const health of [0, 31, 63, 94]) for (const bulk of [0, 31, 63, 94]) {
                    if (!available() || complete()) break;
                    let proposal = withInvestment(root.sets, hp, health);
                    for (const variable of related) proposal = proposal && withInvestment(proposal, variable, bulk);
                    if (!proposal) continue;
                    const candidate = await evaluate(proposal, seed, null, root);
                    if (candidate && candidate.loss < current.loss) current = candidate;
                }
            }
        }
        // hp and defense can sit on a shared knockout plateau
        // cross that plateau with joint proposals before the cheaper coordinate refinement
        for (const hp of variables.filter(variable => variable.stat === 'hp')) {
            const defense = variables.find(variable => variable.key === hp.key && ['def', 'spd'].includes(variable.stat));
            if (!defense) continue;
            const base = current.sets;
            for (const health of [0, 31, 63, 94]) for (const bulk of [0, 31, 63, 94]) {
                if (!available() || complete()) break;
                const first = withInvestment(base, hp, health);
                const proposal = first && withInvestment(first, defense, bulk);
                if (!proposal) continue;
                const candidate = await evaluate(proposal, seed, null, current);
                if (candidate && candidate.loss < current.loss) current = candidate;
            }
        }
        for (const step of [8, 2, 1]) {
            for (const variable of variables) {
                const mon = current.sets.find(entry => entry.key === variable.key).set;
                const center = mon.ivs[variable.stat] + Math.floor(mon.evs[variable.stat] / 4);
                const values = step === 8 ? [0, 16, 31, 40, 48, 56, 64, 72, 80, 88, 94] :
                    [center - 2 * step, center - step, center + step, center + 2 * step];
                for (const value of values) {
                    if (!available() || complete()) break;
                    if (value < 0 || value > 94) continue;
                    const proposal = withInvestment(current.sets, variable, value);
                    if (!proposal) continue;
                    const candidate = await evaluate(proposal, seed, null, current);
                    if (candidate && candidate.loss < current.loss) current = candidate;
                }
            }
        }
    }
    finishAttempt();
    report.candidate_distinct_roots = visitedRoots.size;
    report.elapsed_seconds = (clock() - started) / 1000;
    report.budget_exhausted = !globallyAvailable();
    if (pool) report.candidate_pool = {entries: pool.entries.length, bytes: pool.bytes,
        max_entries: 4, max_bytes: 512 * 1024,
        matched_prefixes: pool.entries.map(entry => entry.matched_boundaries)};
    report.validation_gate_passed = report.independently_verified;
    report.investment_constraints = {status: exactSets.length ? 'sampled_exact_witnesses' : 'inconclusive',
        exhaustive: false, intervals_are_contiguous_feasible_sets: false,
        ranges: investmentRanges(exactSets, variables),
        proposal_ranges: investmentRanges(roots().map(entry => entry.sets), variables)};
    report.assessment = report.validation_gate_passed ? 'complete_native_transition_verified' : 'no_exact_transition_within_joint_fit_budget';
    return report;
}

module.exports = {damageVariables, damageFocus, orderFocus, withInvestment, jointStatAnchors, jointDamageRelations, coupledInvestments, transitionLoss, needsHistorySearch, fitJointTransition, jointSettings};
