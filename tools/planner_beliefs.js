'use strict';

const {isDeepStrictEqual} = require('node:util');
const {performance} = require('node:perf_hooks');
const {PRNG} = require('../external/pokemon-showdown/dist/sim/prng');
const {toID} = require('../external/pokemon-showdown/dist/sim/dex');
const {observeBeliefs} = require('./belief_state');
const {constructOpeningWorld, constructReplayOpening} = require('./opening_world');
const {restorePosition, playerObservation, pendingSides, advancePosition, capturePosition} = require('./position_simulator');
const {decisionActions, UnsupportedPlannerRequest} = require('./planner_actions');
const {mismatchEvidence, recordRejection, revealedConstraints} = require('./planner_evidence');
const {mutateProposal} = require('./planner_recovery');
const {conditionTransition, chanceVariants} = require('./planner_chance');

function worldIdentity(position) {
    const state = JSON.parse(position.state_json);
    delete state.prng; delete state.prngSeed;
    return JSON.stringify(state);
}

function latentIdentity(position) {
    const state = JSON.parse(position.state_json);
    return JSON.stringify([state.sides.map(side => side.pokemon.map(mon =>
        [mon.hp, mon.status, mon.statusState?.time, mon.volatiles])), state.queue, state.field]);
}

function nextSeed(rng) { return Array.from({length: 4}, () => rng.random(65536)); }

function choiceFailure(error) {
    return /\[(?:Invalid|Unavailable) choice\]|incomplete choice/.test(error.message);
}

function queuedEvidence(observations, index) {
    const before = observations[index], after = observations[index + 1];
    if (!before || after?.phase !== 'switch' || before.phase !== 'move' || before.turn !== after.turn) return [];
    const result = [];
    let length = after.log.length;
    // later recorded replacement boundaries can reveal commands already queued on this turn
    // no events from the next turn enter the reconstruction evidence
    for (const view of observations.slice(index + 2)) {
        for (const line of view.log.slice(length)) {
            if (line.startsWith('|turn|')) return result;
            result.push(line);
        }
        length = view.log.length;
        if (view.ended) break;
    }
    return result;
}

function observedResponses(battle, before, after, continuation = []) {
    const opponent = before.side === 'p1' ? 'p2' : 'p1';
    if (!pendingSides(battle).includes(opponent)) return [null];
    const view = playerObservation(battle, opponent), side = battle.getSide(opponent);
    const replacing = view.phase === 'switch';
    const segment = [...after.log.slice(before.log.length),
        ...continuation.filter(line => /^\|(?:move|cant)\|/.test(line))];
    const evidence = [null, null], tera = new Set();
    for (const line of segment) {
        const parts = line.split('|'), actor = /^(p[12])([ab]): (.+)$/.exec(parts[2] || '');
        if (!actor || actor[1] !== opponent) continue;
        const slot = actor[2] === 'a' ? 0 : 1;
        if (parts[1] === '-terastallize' && !replacing) tera.add(slot);
        // only actions by the currently acting pokemon belong to this boundary
        if (!replacing && parts[1] === 'move' && side.active[slot]?.name === actor[3] && !evidence[slot]) {
            const target = /^(p[12])([ab]): /.exec(parts[4] || '');
            evidence[slot] = {kind: 'move', id: toID(parts[3]),
                target: target ? (target[1] === opponent ? -1 : 1) * (target[2] === 'a' ? 1 : 2) : 0};
        }
        if (!replacing && parts[1] === 'cant' && side.active[slot]?.name === actor[3] && !evidence[slot])
            evidence[slot] = {kind: 'move', id: null, target: 0};
        // queued moves after a pivot belong to an earlier command rather than this replacement
        if (parts[1] === 'switch' && !evidence[slot] && (!replacing || view.request.forceSwitch[slot]))
            evidence[slot] = {kind: 'switch', ident: `${opponent}: ${actor[3]}`};
    }
    const turns = decisionActions(view).turns.filter(turn => turn.actions.every((action, slot) => {
        const observed = evidence[slot];
        if (action.tera !== tera.has(slot)) return false;
        if (!observed) return true;
        if (action.kind !== observed.kind) return false;
        if (action.kind === 'switch') return side.pokemon[action.switch - 1]?.fullname === observed.ident;
        return (!observed.id || view.request.active[slot].moves[action.move - 1]?.id === observed.id) &&
            (!action.target || !observed.target || action.target === observed.target);
    }));
    // cover distinct hidden move choices before spending attempts on their unseen targets
    // a prevented move can still have priority even when its identity is not disclosed
    const groups = new Map();
    for (const turn of turns) {
        const key = JSON.stringify(turn.actions.map(action => [action.kind, action.move, action.switch, action.tera]));
        if (!groups.has(key)) groups.set(key, []);
        groups.get(key).push(turn.command);
    }
    const responses = [];
    for (let index = 0; index < turns.length; ++index) {
        let added = false;
        for (const group of groups.values()) if (group[index] !== undefined) { responses.push(group[index]); added = true; }
        if (!added) break;
    }
    return responses;
}

function propagateWorld(position, before, own, after, rng, budget, attempts = 8) {
    const branchSeed = nextSeed(rng);
    const branch = restorePosition(position, {mode: 'sample', seed: branchSeed});
    let responses, pending;
    try {
        if (!isDeepStrictEqual(playerObservation(branch, before.side), before))
            throw new Error('belief parent does not match the previous observation');
        pending = pendingSides(branch);
        if (own && typeof own === 'object' && typeof own.rejected === 'string') {
            if (!budget.available()) return null;
            budget.consume();
            branch.strictChoices = false;
            const accepted = branch.choose(before.side, own.rejected);
            if (!accepted && isDeepStrictEqual(playerObservation(branch, before.side), after)) {
                budget.accept?.({seed: branchSeed, rejected_choice: {side: before.side, command: own.rejected}});
                return capturePosition(branch, position.origin);
            }
            recordRejection(budget.diagnostics, 'rejected_choice_disclosure_mismatch'); return null;
        }
        if (pending.includes(before.side) !== (typeof own === 'string'))
            throw new Error('accepted own command required only for a pending player');
        if (budget.filter_evidence) {
            const conflict = revealedConstraints(branch, after);
            if (conflict) {
                recordRejection(budget.diagnostics, conflict);
                budget.trace?.({stage: 'evidence_filter', reason: conflict, position}); return null;
            }
        }
        try { responses = observedResponses(branch, before, after); }
        catch (error) {
            if (error instanceof UnsupportedPlannerRequest) { recordRejection(budget.diagnostics, 'unsupported_request'); return null; }
            throw error;
        }
    } finally { branch.destroy(); }
    for (let attempt = 0; responses.length && attempt < attempts && budget.available(); ++attempt) {
        const response = responses[attempt % responses.length];
        const opponent = before.side === 'p1' ? 'p2' : 'p1', choices = {};
        if (pending.includes(before.side)) choices[before.side] = own;
        if (pending.includes(opponent)) choices[opponent] = response;
        budget.consume();
        let result;
        const seed = nextSeed(rng);
        try { result = advancePosition(position, choices, {mode: 'sample', seed}); }
        catch (error) { if (choiceFailure(error)) { recordRejection(budget.diagnostics, 'choice_rejected'); continue; } throw error; }
        // matching the entire projection includes pp queues field effects and private updates
        if (isDeepStrictEqual(result.observations[before.side], after)) {
            budget.accept?.({seed, choices}); return result.position;
        }
        const mismatch = mismatchEvidence(result.observations[before.side], after);
        recordRejection(budget.diagnostics, mismatch.kind);
        budget.trace?.({stage: 'simulation', position, choices, seed, mismatch,
            expected: after, actual: result.observations[before.side]});
        budget.consider?.(mismatch);
    }
    if (budget.condition_chance) for (const response of responses.slice(0, 4)) {
        if (!budget.available()) break;
        const opponent = before.side === 'p1' ? 'p2' : 'p1', choices = {};
        if (pending.includes(before.side)) choices[before.side] = own;
        if (pending.includes(opponent)) choices[opponent] = response;
        const conditioned = conditionTransition(position, choices, nextSeed(rng), after, budget);
        if (conditioned.supported) {
            budget.accept?.(conditioned.step);
            recordRejection(budget.diagnostics, 'conditioned_transition_verified');
            return conditioned.position;
        }
    }
    if (!responses.length) {
        recordRejection(budget.diagnostics, 'observed_response_not_in_hypothesis');
        budget.trace?.({stage: 'action_inference', reason: 'observed_response_not_in_hypothesis', position});
    }
    if (!budget.available()) recordRejection(budget.diagnostics, 'replay_budget_exhausted');
    return null;
}

class PlannerBeliefs {
    constructor(options) {
        this.settings = {particles: 2, max_nodes: 256, max_elapsed_ms: 2000, max_boundaries: 128,
            filter_evidence: true, recovery: false, condition_chance: false, rebuild: true, ...options};
        const limits = {particles: 4, max_nodes: 1024, max_elapsed_ms: 10000, max_boundaries: 512};
        if (!Array.isArray(this.settings.seed) || this.settings.seed.length !== 4 ||
                this.settings.seed.some(n => !Number.isInteger(n) || n < 0 || n > 65535) ||
                ['filter_evidence', 'recovery', 'condition_chance', 'rebuild'].some(key => typeof this.settings[key] !== 'boolean') ||
                Object.keys(this.settings).some(key => !['seed', 'filter_evidence', 'recovery', 'condition_chance', 'rebuild'].includes(key) && !Object.hasOwn(limits, key)) ||
                Object.entries(limits).some(([key, max]) => !Number.isInteger(this.settings[key]) ||
                    this.settings[key] < 1 || this.settings[key] > max)) throw new Error('invalid bounded belief settings');
        this.rng = new PRNG(this.settings.seed.join(','));
        this.history = {observations: [], own_choices: []};
        this.worlds = [];
        this.last = null;
        this.bestProposal = null;
        this.firstFailure = null;
        this.lastFailure = null;
        this.paths = new Map();
    }

    update(view, acceptedOwn = null) {
        const facts = observeBeliefs(view), previous = this.history.observations.at(-1);
        if (previous && (view.side !== previous.side || view.turn < previous.turn ||
                previous.log.some((line, i) => line !== view.log[i])))
            throw new Error('belief updates require chronological observations from the same player');
        if (!previous && acceptedOwn !== null) throw new Error('opening update cannot include a previous choice');
        if (previous && isDeepStrictEqual(previous, view)) return this.last;
        const started = performance.now();
        this.lastFailure = null;
        let activePath = null;
        const nextPaths = new Map();
        let nodes = 0;
        const rejections = {};
        let firstTrace = null;
        let simulationTrace = null;
        const budget = {available: () => nodes < this.settings.max_nodes &&
            performance.now() - started < this.settings.max_elapsed_ms, consume: () => ++nodes,
            diagnostics: rejections, filter_evidence: this.settings.filter_evidence,
            condition_chance: this.settings.condition_chance,
            trace: trace => {
                if (!this.firstFailure && !firstTrace) firstTrace = structuredClone(trace);
                if (!simulationTrace && trace.stage === 'simulation')
                    simulationTrace = structuredClone(trace);
            }, accept: step => {
                if (activePath) activePath = {...activePath, steps: [...activePath.steps, step]};
            }};
        const report = {supported: false, particles: 0, retained: 0, rebuilt: 0, diversified: 0, nodes: 0,
            calibrated: false, reason: null, training_eligible: false, rejections};
        if (this.history.observations.length >= this.settings.max_boundaries ||
                Buffer.byteLength(JSON.stringify(this.history)) + Buffer.byteLength(JSON.stringify(view)) > 16 * 1024 ** 2) {
            this.worlds = []; return this.last = {...report, reason: 'history_capacity_exhausted'};
        }
        if (previous) this.history.own_choices.push(acceptedOwn);
        this.history.observations.push(structuredClone(view));
        const propagateOnly = facts.issues.length && this.settings.condition_chance && this.worlds.length > 0;
        if (facts.issues.length && !propagateOnly) {
            this.worlds = []; return this.last = {...report, reason: 'unsupported_visible_evidence', issues: facts.issues};
        }
        if (propagateOnly) budget.filter_evidence = false;
        const survivors = [];
        const identities = new Set(), transitions = [];
        if (previous) for (const [index, position] of this.worlds.entries()) {
            if (!budget.available()) break;
            activePath = this.paths.get(position.state_json) || null;
            let spent = 0;
            const allowance = Math.max(1, Math.floor((this.settings.max_nodes - nodes) / (this.worlds.length - index)));
            const parentBudget = {...budget, available: () => budget.available() && spent < allowance,
                consume: () => { ++spent; budget.consume(); }};
            const next = propagateWorld(position, previous, acceptedOwn, view, this.rng, parentBudget);
            if (next && !identities.has(worldIdentity(next))) {
                identities.add(worldIdentity(next));
                survivors.push(next); ++report.retained;
                if (activePath) nextPaths.set(next.state_json, activePath);
                if (activePath?.steps.at(-1)?.choices) transitions.push({parent: position, next, path: activePath});
            }
        }
        // keep distinct hidden hp and duration outcomes while they still match the observed boundary
        // different replay seeds alone do not make distinct hidden worlds
        if (previous && this.settings.condition_chance && survivors.length < this.settings.particles)
            for (const transition of transitions) {
                if (!budget.available() || survivors.length >= this.settings.particles) break;
                const latent = latentIdentity(transition.next);
                const variants = chanceVariants(transition.parent, transition.path.steps.at(-1), view, budget, 8,
                    position => !identities.has(worldIdentity(position)) && latentIdentity(position) !== latent);
                for (const variant of variants) {
                    if (survivors.length >= this.settings.particles) break;
                    const identity = worldIdentity(variant.position);
                    if (identities.has(identity)) continue;
                    identities.add(identity); survivors.push(variant.position); ++report.diversified;
                    nextPaths.set(variant.position.state_json, {...transition.path,
                        steps: [...transition.path.steps.slice(0, -1), variant.step]});
                }
            }
        // replenish from revealed history without patching inconsistent surviving states
        let bestDistance = Infinity;
        for (let attempt = 0; this.settings.rebuild && !facts.issues.length && survivors.length < this.settings.particles && attempt < 64 && budget.available(); ++attempt) {
            budget.consume();
            const settings = {seed: nextSeed(this.rng), chance_seed: nextSeed(this.rng), attempts: 1};
            if (this.settings.recovery && this.bestProposal && attempt % 2) {
                const proposal = mutateProposal(this.bestProposal, this.rng);
                for (const known of facts.opponent.pokemon) {
                    const entry = proposal.find(p => p.key === known.key);
                    if (!entry) continue;
                    entry.set.moves = [...new Set([...known.moves, ...entry.set.moves])].slice(0, 4);
                    if (known.tera_type) entry.set.teraType = known.tera_type;
                    if (known.ability) entry.set.ability = known.ability;
                    if (known.item) entry.set.item = known.item.last_revealed;
                }
                settings.proposal_sets = proposal;
            }
            const opening = previous ? constructReplayOpening(this.history.observations[0], view, settings) :
                constructOpeningWorld(view, settings);
            if (!opening.supported) {
                for (const [kind, count] of Object.entries(opening.rejected))
                    rejections[kind] = (rejections[kind] || 0) + count;
                continue;
            }
            let position = opening.position;
            activePath = {opening: opening.position, steps: []};
            for (let i = 1; position && i < this.history.observations.length; ++i) {
                budget.consider = mismatch => {
                    const distance = (this.history.observations.length - i) * 10000 + mismatch.distance;
                    if (distance < bestDistance) {
                        bestDistance = distance; this.bestProposal = structuredClone(opening.opponent_hypotheses);
                    }
                };
                position = propagateWorld(position, this.history.observations[i - 1],
                    this.history.own_choices[i - 1], this.history.observations[i], this.rng, budget);
            }
            if (position && !identities.has(worldIdentity(position))) {
                identities.add(worldIdentity(position));
                survivors.push(position); ++report.rebuilt;
                nextPaths.set(position.state_json, activePath);
                this.bestProposal = structuredClone(opening.opponent_hypotheses);
            }
        }
        this.worlds = survivors;
        this.paths = nextPaths;
        if (previous && !survivors.length) {
            const failure = {version: 1, training_eligible: false, source: 'player_observations_and_sampled_world_only',
                history: structuredClone(this.history), settings: this.settings, rejections,
                trace: firstTrace, simulation_trace: simulationTrace};
            this.lastFailure = Buffer.byteLength(JSON.stringify(failure)) <= 512 * 1024 ? failure :
                {version: 1, reason: 'failure_capture_size_limit', rejections};
            if (!this.firstFailure) this.firstFailure = this.lastFailure;
        }
        return this.last = {...report, supported: survivors.length > 0, particles: survivors.length, nodes,
            propagation_only: !!propagateOnly, chance_model: this.settings.condition_chance ? 'independent_legal_events' : 'native_seed_samples',
            reason: survivors.length ? null : 'no_observation_consistent_world',
            budget_exhausted: !budget.available(),
            elapsed_seconds: (performance.now() - started) / 1000};
    }
}

module.exports = {PlannerBeliefs, propagateWorld, observedResponses, queuedEvidence, nextSeed, choiceFailure};
