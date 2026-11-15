'use strict';

const {isDeepStrictEqual} = require('node:util');
const {restorePosition, capturePosition, playerObservation, pendingSides, advancePosition} = require('./position_simulator');

function replayConditioned(position, choices, seed, tape = [], expected = null) {
    if (!Array.isArray(tape) || tape.length > 512 || tape.some((draw, index) => !draw ||
            !Number.isInteger(draw.index) || draw.index < 0 || draw.index >= 512 ||
            !Number.isInteger(draw.from) || !Number.isInteger(draw.to) || draw.to <= draw.from ||
            !Number.isInteger(draw.value) || draw.value < draw.from || draw.value >= draw.to ||
            tape.slice(0, index).some(prior => prior.index === draw.index)))
        throw new Error('bounded legal integer chance tape required');
    const battle = restorePosition(position, {mode: 'sample', seed}), draws = [];
    const forced = new Map(tape.map(draw => [draw.index, draw]));
    let kind = 'event';
    try {
        const random = battle.prng.random;
        battle.prng.random = function (...args) {
            if (draws.length >= 512) throw new Error('conditioned replay draw limit exceeded');
            const natural = random.apply(this, args), index = draws.length;
            const from = args.length > 1 && args[1] ? Math.floor(args[0]) : 0;
            const to = args.length > 1 && args[1] ? Math.floor(args[1]) : Math.floor(args[0]);
            const assignment = forced.get(index);
            if (assignment && (assignment.from !== from || assignment.to !== to))
                throw new Error('chance tape does not match the native draw domain');
            const value = assignment?.value ?? natural;
            const visible = expected ? playerObservation(battle, expected.side).log : null;
            draws.push({index, from: Number.isFinite(from) ? from : null,
                to: Number.isFinite(to) ? to : null, value, kind,
                visible_prefix: visible?.length ?? 0,
                prefix_matches: !visible || visible.every((line, index) => line === expected.log[index] ||
                    line.startsWith('|move|') && expected.log[index]?.startsWith('|move|') &&
                    line.split('|').slice(0, 4).join('|') === expected.log[index].split('|').slice(0, 4).join('|'))});
            return value;
        };
        const randomizer = battle.randomizer;
        battle.randomizer = function (...args) {
            const previous = kind; kind = 'damage';
            try { return randomizer.apply(this, args); } finally { kind = previous; }
        };
        const required = pendingSides(battle);
        if (Object.keys(choices).length !== required.length || required.some(side => typeof choices[side] !== 'string'))
            throw new Error('conditioned replay requires complete native choices');
        for (const side of required) if (!battle.choose(side, choices[side])) throw new Error('conditioned replay rejected choice');
        if (tape.some(draw => draw.index >= draws.length)) throw new Error('chance tape contains an unused draw');
        return {position: capturePosition(battle, position.origin),
            observations: Object.fromEntries(['p1', 'p2'].map(side => [side, playerObservation(battle, side)])), draws};
    } finally { battle.destroy(); }
}

function replayStep(position, step) {
    if (step.rejected_choice) {
        const rejected = step.rejected_choice;
        if (!['p1', 'p2'].includes(rejected.side) || typeof rejected.command !== 'string' ||
                step.chance_model !== undefined || step.tape !== undefined || step.choices !== undefined)
            throw new Error('invalid rejected choice witness');
        const branch = restorePosition(position, {mode: 'sample', seed: step.seed});
        try {
            branch.strictChoices = false;
            if (branch.choose(rejected.side, rejected.command)) throw new Error('rejected choice witness was accepted');
            return {position: capturePosition(branch, position.origin),
                observations: Object.fromEntries(['p1', 'p2'].map(side => [side, playerObservation(branch, side)]))};
        } finally { branch.destroy(); }
    }
    if (step.chance_model === undefined) {
        if (step.tape !== undefined) throw new Error('chance tape requires an explicit model');
        return advancePosition(position, step.choices, {mode: 'sample', seed: step.seed});
    }
    if (step.chance_model !== 'independent_legal_events' || !Array.isArray(step.tape))
        throw new Error('unknown replay chance model');
    return replayConditioned(position, step.choices, step.seed, step.tape);
}

function projectionLoss(actual, expected) {
    if (isDeepStrictEqual(actual, expected)) return 0;
    let index = 0;
    while (index < expected.log.length && actual.log[index] === expected.log[index]) ++index;
    const health = line => /^\|-(?:damage|heal)\|[^|]+\|(\d+)\/(\d+)/.exec(line || '');
    const a = health(actual.log[index]), b = health(expected.log[index]);
    const left = (actual.log[index] || '').split('|'), right = (expected.log[index] || '').split('|');
    const distance = a && b ? Math.abs(Number(a[1]) / Number(a[2]) - Number(b[1]) / Number(b[2])) :
        left[1] === 'move' && right[1] === 'move' && left[2] === right[2] && left[3] === right[3] ? 0.25 :
            left[1] === right[1] && left[2] === right[2] ? 0.5 : 1;
    // earlier exact events outrank numerical closeness at a later incompatible boundary
    const leftTail = actual.log.slice(index, index + 128), rightTail = expected.log.slice(index, index + 128);
    let row = Array.from({length: rightTail.length + 1}, (_, offset) => offset);
    for (const [offset, line] of leftTail.entries()) {
        const next = [offset + 1];
        for (let column = 1; column <= rightTail.length; ++column)
            next[column] = Math.min(row[column] + 1, next[column - 1] + 1,
                row[column - 1] + 2 * Number(line !== rightTail[column - 1]));
        row = next;
    }
    // a secondary effect can hide a second mismatch at the same log offset
    // suffix alignment breaks that plateau without outranking the first differing event
    const suffix = row.at(-1) / 256;
    return (expected.log.length - index) * 1000 + distance + 0.001 + suffix * 0.000001;
}

function assignments(draw) {
    if (!Number.isInteger(draw.from) || !Number.isInteger(draw.to) || draw.to <= draw.from) return [];
    const size = draw.to - draw.from;
    return size <= 16 ? Array.from({length: size}, (_, index) => draw.from + index) :
        [...new Set([draw.from, draw.from + Math.floor(size / 4), draw.from + Math.floor(size / 2), draw.to - 1])];
}

function conditionTransition(position, choices, seed, expected, budget) {
    if (!budget.available()) return {supported: false, reason: 'conditioned_transition_budget_exhausted'};
    const initial = replayConditioned(position, choices, seed, [], expected);
    let best = {result: initial, loss: projectionLoss(initial.observations[expected.side], expected)};
    budget.consume();
    const seen = new Set();
    // coordinate sweeps condition event outcomes without altering hp stats requests or logs
    // failure to find a tape is inconclusive rather than proof that a build is impossible
    for (let pass = 0; pass < 32 && best.loss && budget.available(); ++pass) {
        let improved = false;
        const order = best.result.draws.filter(draw => draw.prefix_matches).sort((a, b) =>
            b.visible_prefix - a.visible_prefix || Number(b.kind === 'damage') - Number(a.kind === 'damage') || b.index - a.index);
        for (const draw of order) {
            if (best.result.draws[draw.index]?.from !== draw.from || best.result.draws[draw.index]?.to !== draw.to) continue;
            for (const value of assignments(draw)) {
                if (!budget.available() || best.loss === 0) break;
                const prefix = best.result.draws.filter(prior => prior.index < draw.index && Number.isInteger(prior.to))
                    .map(({index, from, to, value}) => ({index, from, to, value}));
                prefix.push({index: draw.index, from: draw.from, to: draw.to, value});
                const complete = best.result.draws.filter(prior => Number.isInteger(prior.to) && prior.to > prior.from)
                    .map(({index, from, to, value: recorded}) => ({index, from, to, value: index === draw.index ? value : recorded}));
                const key = JSON.stringify(complete);
                if (seen.has(key)) continue;
                seen.add(key); budget.consume();
                let result;
                // spread attacks can calculate later critical rolls before emitting earlier damage lines
                // preserve compatible suffix draws instead of undoing already matched evidence
                try { result = replayConditioned(position, choices, seed, complete, expected); }
                catch (error) {
                    if (!/chance tape does not match|unused draw/.test(error.message)) throw error;
                    if (!budget.available()) break;
                    budget.consume();
                    try { result = replayConditioned(position, choices, seed, prefix, expected); }
                    catch (error) {
                        if (/chance tape does not match|unused draw/.test(error.message)) continue;
                        throw error;
                    }
                }
                const loss = projectionLoss(result.observations[expected.side], expected);
                if (loss < best.loss) { best = {result, loss}; improved = true; }
            }
        }
        if (!improved) break;
    }
    if (best.loss || !budget.available()) return {supported: false, reason: 'no_exact_conditioned_transition_within_budget',
        best_loss: best.loss, candidate: best.result};
    const tape = best.result.draws.filter(draw => Number.isInteger(draw.to) && draw.to > draw.from)
        .map(({index, from, to, value}) => ({index, from, to, value}));
    const step = {seed, choices, tape, chance_model: 'independent_legal_events'};
    budget.consume();
    const verified = replayStep(position, step);
    if (!isDeepStrictEqual(verified.observations[expected.side], expected))
        throw new Error('conditioned witness failed independent native replay');
    return {supported: true, position: verified.position, step, calibrated: false,
        native_seed_witness: false, chance_model: step.chance_model};
}

function chanceVariants(position, step, expected, budget, limit = 8, accept = () => true) {
    if (!budget.available()) return [];
    budget.consume();
    const base = replayConditioned(position, step.choices, step.seed, step.tape || []), variants = [];
    const latent = base.draws.filter(draw => draw.to - draw.from > 1 &&
        (draw.kind === 'damage' || draw.kind === 'event' && draw.to - draw.from <= 8))
        .sort((a, b) => Number(b.kind === 'event' && b.from >= 2) - Number(a.kind === 'event' && a.from >= 2) ||
            Number(b.kind === 'damage') - Number(a.kind === 'damage') || b.index - a.index);
    for (const draw of latent) for (const value of draw.kind === 'damage' ?
        [0, 15, 8, 4, 12, 2, 6, 10, 14, 1, 3, 5, 7, 9, 11, 13] : assignments(draw)) {
        if (!budget.available() || variants.length >= limit) return variants;
        if (value === draw.value) continue;
        const tape = base.draws.filter(entry => Number.isInteger(entry.to) && entry.to > entry.from)
            .map(({index, from, to, value: recorded}) => ({index, from, to, value: index === draw.index ? value : recorded}));
        budget.consume();
        let result;
        try { result = replayConditioned(position, step.choices, step.seed, tape); }
        catch (error) { if (/chance tape/.test(error.message)) continue; throw error; }
        if (!isDeepStrictEqual(result.observations[expected.side], expected) ||
                result.position.state_json === base.position.state_json ||
                !accept(result.position) ||
                variants.some(variant => variant.position.state_json === result.position.state_json)) continue;
        variants.push({position: result.position, step: {...step, tape, chance_model: 'independent_legal_events'}});
    }
    return variants;
}

module.exports = {replayConditioned, replayStep, projectionLoss, conditionTransition, chanceVariants};
