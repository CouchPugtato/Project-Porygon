'use strict';

const {isDeepStrictEqual} = require('node:util');
const {createHash} = require('node:crypto');
const {PRNG} = require('../external/pokemon-showdown/dist/sim/prng');
const {restorePosition, playerObservation, pendingSides} = require('./position_simulator');
const {observedResponses, queuedEvidence, nextSeed} = require('./planner_beliefs');
const {UnsupportedPlannerRequest} = require('./planner_actions');
const {conditionTransition, chanceVariants, replayStep} = require('./planner_chance');

function latentState(position) {
    const state = JSON.parse(position.state_json), result = {};
    for (const side of state.sides) for (const mon of side.pokemon)
        result[`${side.id}: ${mon.set.name || mon.set.species}`] = {hp: mon.hp,
            status: JSON.stringify([mon.status, mon.statusState])};
    return result;
}

function cappedDrainMismatch(actual, expected) {
    if (!actual) return false;
    let index = 0;
    while (index < expected.log.length && actual.log[index] === expected.log[index]) ++index;
    const line = expected.log[index] || '', other = actual.log[index] || '';
    const parts = line.split('|'), prior = expected.log[index - 1] || '';
    return parts[1] === '-heal' && parts.includes('[from] drain') &&
        other.startsWith(`|-heal|${parts[2]}|`) && parts.some(part => part.startsWith('[of] ')) &&
        prior.startsWith('|-damage|') && prior.split('|')[3] === '0 fnt';
}

function prioritizeCause(stack, frame, actual, expected, spareBytes) {
    if (!actual) return 0;
    let index = 0;
    while (index < expected.log.length && actual.log[index] === expected.log[index]) ++index;
    const parts = (expected.log[index] || '').split('|');
    const health = ['-damage', '-heal'].includes(parts[1]);
    const status = ['cant', '-curestatus', '-status'].includes(parts[1]);
    if (!health && !status) return 0;
    const keys = [parts[2], ...parts.filter(part => part.startsWith('[of] ')).map(part => part.slice(5))]
        .filter(Boolean).map(key => key.replace(/^(p[12])[ab]: /, '$1: '))
        .filter(key => !health || !key.startsWith(`${expected.side}: `));
    const field = health ? 'hp' : 'status';
    const direction = cappedDrainMismatch(actual, expected) ?
        Math.sign(Number.parseInt(parts[3]) - Number.parseInt(actual.log[index].split('|')[3])) : 0;
    return prioritizeQuantity(stack, frame, {keys, field, direction}, spareBytes);
}

function prioritizeQuantity(stack, frame, focus, spareBytes) {
    const {keys, field} = focus;
    const cause = JSON.stringify(focus);
    // revisit a compatible alternative that changes the implicated hidden quantity first
    // ordering only rather than pruning any remaining feasible history
    for (let offset = stack.length - 1; offset >= 0; --offset) {
        const alternate = stack[offset], baseline = frame.latent_trail[alternate.steps.length];
        const other = alternate.latent_trail.at(-1);
        const pending = alternate.variant_result && latentState(alternate.variant_result.position);
        if (alternate.focused_causes?.includes(cause)) continue;
        if (baseline && keys.some(key => baseline[key]?.[field] !== other[key]?.[field] ||
                pending && pending[key]?.[field] !== other[key]?.[field])) {
            let added = 0;
            if (alternate.variant_result) {
                const focused = {...alternate, focus,
                    focused_causes: [...(alternate.focused_causes || []), cause]};
                added = Buffer.byteLength(JSON.stringify(focused)) - Buffer.byteLength(JSON.stringify(alternate));
                if (added <= spareBytes) {
                    alternate.focus = focused.focus; alternate.focused_causes = focused.focused_causes;
                }
                else added = 0;
            }
            stack.splice(offset, 1); stack.push(alternate); return added;
        }
    }
    return 0;
}

async function repairConditionedHistory(path, history, seed, budget) {
    const report = {supported: false, reason: 'no_exact_history_within_budget', witnesses: [],
        chance_model: 'independent_legal_events', native_seed_witness: false, visited: 0, backtracks: 0};
    if (history.observations.length < 2 || history.observations.length > 128 ||
            history.own_choices.length !== history.observations.length - 1 ||
            history.own_choices.some(choice => choice !== null && typeof choice !== 'string' &&
                !(typeof choice === 'object' && typeof choice.rejected === 'string')))
        return {...report, reason: 'ordinary_bounded_history_required'};
    const side = history.observations[0].side, opponent = side === 'p1' ? 'p2' : 'p1';
    const rng = new PRNG(seed.join(','));
    const stack = [{position: path.opening, steps: [], latent_trail: [latentState(path.opening)]}];
    const visited = new Set();
    let stackBytes = Buffer.byteLength(JSON.stringify(stack[0]));
    while (stack.length && budget.available()) {
        if (report.visited % 8 === 0) await budget.wait?.();
        if (!budget.available()) break;
        const frame = stack.pop(); stackBytes -= Buffer.byteLength(JSON.stringify(frame));
        const index = frame.steps.length;
        const identity = createHash('sha256').update(JSON.stringify([index, frame.position.state_json,
            frame.response_offset || 0, frame.variant_result?.step, frame.focus])).digest('hex');
        if (visited.has(identity)) continue;
        if (visited.size >= 8192) return {...report, reason: 'history_search_capacity_exhausted'};
        visited.add(identity); ++report.visited;
        if (index === history.observations.length - 1) {
            let position = path.opening;
            for (const [boundary, step] of frame.steps.entries()) {
                if (!budget.available()) return {...report, reason: 'independent_replay_budget_exhausted'};
                budget.consume();
                const verified = replayStep(position, step);
                if (!isDeepStrictEqual(verified.observations[side], history.observations[boundary + 1]))
                    throw new Error('conditioned history failed independent native replay');
                position = verified.position;
            }
            return {...report, supported: true, reason: 'complete_conditioned_history_verified',
                witnesses: [{opening: path.opening, steps: frame.steps, position}]};
        }
        const before = history.observations[index], expected = history.observations[index + 1];
        if (frame.variant_result) {
            const baseline = frame.focus && latentState(frame.variant_result.position);
            const variants = chanceVariants(frame.position, frame.variant_result.step, expected, budget, 8,
                position => {
                    if (!frame.focus) return true;
                    const candidate = latentState(position);
                    return frame.focus.keys.some(key => frame.focus.direction ?
                        (candidate[key]?.hp - baseline[key]?.hp) * frame.focus.direction > 0 :
                        candidate[key]?.[frame.focus.field] !== baseline[key]?.[frame.focus.field]);
                });
            if (frame.focus) {
                // focused alternatives first without discarding the ordinary uncertainty branches
                const fallback = {...frame}; delete fallback.focus;
                const bytes = Buffer.byteLength(JSON.stringify(fallback));
                if (stack.length < 128 && stackBytes + bytes <= 16 * 1024 ** 2) {
                    stack.push(fallback); stackBytes += bytes;
                }
            }
            for (const variant of variants.reverse()) {
                const child = {position: variant.position, steps: [...frame.steps, variant.step],
                    latent_trail: [...frame.latent_trail, latentState(variant.position)]};
                const bytes = Buffer.byteLength(JSON.stringify(child));
                if (stack.length >= 128 || stackBytes + bytes > 16 * 1024 ** 2) break;
                stack.push(child); stackBytes += bytes;
            }
            if (frame.focus && !variants.length)
                stackBytes += prioritizeQuantity(stack, frame, frame.focus, 16 * 1024 ** 2 - stackBytes);
            continue;
        }
        if (typeof history.own_choices[index] === 'object' && history.own_choices[index] !== null) {
            const step = {seed: path.steps[index]?.seed || seed,
                rejected_choice: {side, command: history.own_choices[index].rejected}};
            budget.consume();
            const next = replayStep(frame.position, step);
            if (isDeepStrictEqual(next.observations[side], expected)) {
                const child = {position: next.position, steps: [...frame.steps, step],
                    latent_trail: [...frame.latent_trail, latentState(next.position)]};
                const bytes = Buffer.byteLength(JSON.stringify(child));
                if (stack.length < 128 && stackBytes + bytes <= 16 * 1024 ** 2) { stack.push(child); stackBytes += bytes; }
            } else ++report.backtracks;
            continue;
        }
        const branch = restorePosition(frame.position, {mode: 'sample', seed});
        let responses, pending;
        try {
            if (!isDeepStrictEqual(playerObservation(branch, side), before))
                throw new Error('history repair root differs from the recorded boundary');
            pending = pendingSides(branch);
            responses = observedResponses(branch, before, expected, queuedEvidence(history.observations, index));
        } catch (error) {
            if (!(error instanceof UnsupportedPlannerRequest)) throw error;
            continue;
        } finally { branch.destroy(); }
        const preferred = path.steps[index]?.choices?.[opponent];
        if (responses.includes(preferred)) responses = [preferred, ...responses.filter(response => response !== preferred)];
        const children = [];
        const offset = frame.response_offset || 0;
        let deferred = null;
        let deferredVariants = null;
        let failedObservation = null;
        let failedLoss = Infinity;
        for (let responseIndex = offset; responseIndex < Math.min(responses.length, 16); ++responseIndex) {
            const response = responses[responseIndex];
            if (!budget.available()) break;
            const choices = {};
            if (pending.includes(side)) choices[side] = history.own_choices[index];
            if (pending.includes(opponent)) choices[opponent] = response;
            let localNodes = 0;
            const local = {available: () => budget.available() && localNodes < 512,
                consume: () => { ++localNodes; budget.consume(); }};
            const draw = path.steps[index]?.seed || nextSeed(rng);
            let result;
            if (path.steps[index]) {
                try {
                    const step = {...path.steps[index], choices};
                    budget.consume();
                    const replayed = replayStep(frame.position, step);
                    if (isDeepStrictEqual(replayed.observations[side], expected))
                        result = {supported: true, position: replayed.position, step};
                } catch (error) { if (!/chance tape|choice|complete native choices/.test(error.message)) throw error; }
            }
            if (!result) result = conditionTransition(frame.position, choices, draw, expected, local);
            if (!result.supported) {
                // failed continuations guide build search without becoming accepted histories
                if (result.candidate) budget.onMismatch?.({position: frame.position,
                    steps: frame.steps, choices, seed: draw, actual: result.candidate.observations[side],
                    expected, boundary: index + 1});
                if (result.candidate && result.best_loss < failedLoss) {
                    failedLoss = result.best_loss; failedObservation = result.candidate.observations[side];
                }
                // capped healing exposes earlier exact hp hidden behind a public percentage
                // keep other commands available while revisiting that earlier uncertainty first
                if (cappedDrainMismatch(result.candidate?.observations[side], expected)) {
                    if (responseIndex + 1 < Math.min(responses.length, 16))
                        deferred = {...frame, response_offset: responseIndex + 1};
                    break;
                }
                continue;
            }
            children.push({position: result.position, steps: [...frame.steps, result.step],
                latent_trail: [...frame.latent_trail, latentState(result.position)]});
            // postpone uncertainty expansion until a later observation rejects the preferred continuation
            // unchanged verified prefixes need one replay rather than a fresh roll sweep at every boundary
            deferredVariants = {...frame, variant_result: {position: result.position, step: result.step}};
            if (responseIndex + 1 < Math.min(responses.length, 16))
                deferred = {...frame, response_offset: responseIndex + 1};
            break;
        }
        if (!children.length) {
            ++report.backtracks;
        }
        // bounded depth first alternatives retain hidden duration possibilities until later evidence resolves them
        // no changed duration or other hidden state enters a witness without replay from the opening
        for (const child of [...(deferredVariants ? [deferredVariants] : []), ...(deferred ? [deferred] : []), ...children.reverse()]) {
            const bytes = Buffer.byteLength(JSON.stringify(child));
            if (stack.length >= 128 || stackBytes + bytes > 16 * 1024 ** 2) break;
            stack.push(child); stackBytes += bytes;
        }
        if (!children.length)
            stackBytes += prioritizeCause(stack, frame, failedObservation, expected, 16 * 1024 ** 2 - stackBytes);
    }
    return report;
}

module.exports = {repairConditionedHistory};
