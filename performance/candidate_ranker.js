'use strict';

const { Dex } = require('../external/pokemon-showdown/dist/sim');
const { Field, hit } = require('./defense');
const { canonical } = require('./expanded_actions');
const { category } = require('./interventions');
const { broaden } = require('./strategic_search');

function actionFeatures(view, proposals) {
    const board = new Field();
    for (const line of view.log) if (line) board.event(line);
    const [own, enemy] = board.view(view.request);
    const scores = new Map(proposals.pool.map(option => [canonical(option.command), option.score]));
    const best = proposals.pool[0]?.score ?? 0;
    const late = own.alive <= 2 || enemy.alive <= 2;
    return command => {
        const key = canonical(command);
        const kind = category(view.request, key);
        const damage = [0, 0];
        let priority = 0, spread = 0, status = 0, misses = 0, protects = 0, exposed = 0;
        for (const [slot, part] of key.split(/,\s*/).entries()) {
            const [action, number, target] = part.split(' ');
            if (action !== 'move') continue;
            const move = Dex.moves.get(view.request.active[slot]?.moves[number - 1]?.id ?? '');
            const user = own.active[slot];
            if (!user?.hp) continue;
            if (move.category === 'Status') {
                status++;
                if (move.volatileStatus === 'protect') protects += 1 - user.hp;
                continue;
            }
            const accuracy = move.accuracy === true ? 1 : move.accuracy / 100;
            const multi = ['allAdjacent', 'allAdjacentFoes'].includes(move.target);
            spread += Number(multi);
            priority += Number(move.priority > 0);
            misses += 1 - accuracy;
            exposed += 1 - user.hp;
            for (const [index, opponent] of enemy.active.entries()) {
                if (!opponent?.hp || (!multi && Number(target) !== index + 1)) continue;
                damage[index] += hit(board, user, opponent, move, enemy) * accuracy;
            }
        }
        let effective = 0, excess = 0, knockouts = 0;
        for (const [index, amount] of damage.entries()) {
            const health = enemy.active[index]?.hp ?? 0;
            effective += Math.min(amount, health);
            excess += Math.max(0, amount - health);
            knockouts += Number(health > 0 && amount >= health);
        }
        const tactical = scores.get(key);
        const inputs = [Number(tactical !== undefined), (tactical ?? best) - best, Number(tactical === best),
            Number(kind === 'switch'), Number(kind === 'protection'), Number(kind === 'tera'), status,
            priority, spread, misses, protects, exposed, effective, Math.min(2, excess), knockouts];
        if (!inputs.every(Number.isFinite)) throw Error('nonfinite candidate feature');
        return inputs.concat(inputs.map(value => late ? value : 0));
    };
}

function score(weights, inputs) {
    if (weights.length !== inputs.length) throw Error('incorrect ranker dimensions');
    return inputs.reduce((sum, value, index) => sum + value * weights[index], 0);
}

function fit(groups, penalty) {
    const weights = groups[0][0].inputs.map(() => 0);
    const pairs = [];
    for (const group of groups) {
        for (const [index, first] of group.entries()) {
            for (const second of group.slice(index + 1)) {
                const gap = first.value - second.value;
                if (Math.abs(gap) < 0.015) continue;
                pairs.push({ inputs: first.inputs.map((value, column) => (value - second.inputs[column]) * Math.sign(gap)),
                    weight: Math.min(0.25, Math.abs(gap)) / group.length ** 2 });
            }
        }
    }
    const total = pairs.reduce((sum, pair) => sum + pair.weight, 0);
    if (!total) throw Error('no distinguishable action pairs');
    for (let iteration = 0; iteration < 100; iteration++) {
        const gradient = weights.map(value => -penalty * value);
        for (const pair of pairs) {
            const step = pair.weight / total / (1 + Math.exp(score(weights, pair.inputs)));
            for (let column = 0; column < weights.length; column++) gradient[column] += step * pair.inputs[column];
        }
        for (let column = 0; column < weights.length; column++) weights[column] += gradient[column];
    }
    return { weights, penalty, pairs: pairs.length };
}

function shortlist(model, view, proposals, played, simulated, width) {
    const baseline = broaden(played, proposals, simulated, width);
    if (!model || width < 3 || proposals.pool.length < 2) return baseline;
    const features = actionFeatures(view, proposals);
    const excluded = new Set([played, ...simulated].map(canonical));
    const ranked = proposals.pool.filter(option => !excluded.has(canonical(option.command)))
        .map(option => ({ command: option.command, value: score(model.weights, features(option.command)) }))
        .sort((first, second) => second.value - first.value);
    const selected = new Map();
    for (const command of [played, ...ranked.slice(0, model.slots).map(row => row.command), ...baseline]) {
        if (!selected.has(canonical(command))) selected.set(canonical(command), command);
    }
    return [...selected.values()].slice(0, width);
}

module.exports = { actionFeatures, score, fit, shortlist };
