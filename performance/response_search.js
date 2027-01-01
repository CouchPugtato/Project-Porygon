'use strict';

const { inferenceSeed } = require('../tools/counterfactual_rollout');
const { profile, options } = require('./opponent_policy');
const { distribution } = require('./reply_model');

function responsePolicy(view, seed, model, adaptive) {
    const history = profile(view);
    return ({ world, response }, scenarioSeed) => {
        const quantile = (inferenceSeed(seed, world, 383) / 2147483648 +
            ((response - world + 64) % 4) / 2) % 1;
        return (board, request, message, data) => {
            const actions = options(board, request, message, data, history, world, scenarioSeed);
            const probabilities = distribution(actions, model, adaptive);
            let cumulative = 0;
            for (const [index, probability] of probabilities.entries()) {
                cumulative += probability;
                if (cumulative > quantile) return actions[index].i;
            }
            return actions.at(-1).i;
        };
    };
}

function mixedChoice(groups, risk, seed, threshold) {
    if (!(risk >= 0 && risk <= 1) || groups.length < 2) throw Error('invalid response game');
    const candidates = new Set([0, 1]);
    const weights = groups.map(group => group[0].weight);
    const total = weights.reduce((sum, weight) => sum + weight, 0);
    const effective = total ** 2 / weights.reduce((sum, weight) => sum + weight ** 2, 0);
    if (!(effective > 1)) throw Error('missing response evidence');
    for (const group of groups) {
        if (group.length !== 2 || group.some(row => row.scores.length !== 2 || !row.scores.every(Number.isFinite)))
            throw Error('expected two actions and two replies');
        const [first, second] = group.map(row => row.scores);
        const gap = first[0] - second[0];
        const crossing = gap / (gap + second[1] - first[1]);
        if (crossing > 0 && crossing < 1) candidates.add(crossing);
    }
    function payoff(group, probability) {
        const [first, second] = group.map(({ scores }) => scores[0] + probability * (scores[1] - scores[0]));
        return (1 - risk) * (first + second) / 2 + risk * Math.min(first, second);
    }
    const baseline = groups.map(group => payoff(group, 0));
    let best = { probability: 0, gain: 0, error: 0 };
    for (const probability of candidates) {
        const deltas = groups.map((group, index) => payoff(group, probability) - baseline[index]);
        const gain = deltas.reduce((sum, delta, index) => sum + weights[index] * delta, 0) / total;
        const variance = deltas.reduce((sum, delta, index) => sum + weights[index] * (delta - gain) ** 2, 0) / total;
        const error = Math.sqrt(variance / (effective - 1));
        if (gain > best.gain) best = { probability, gain, error };
    }
    const change = best.gain > threshold + 0.5 * best.error &&
        inferenceSeed(seed, 0, 384) / 2147483648 < best.probability;
    return { ...best, change };
}

module.exports = { responsePolicy, mixedChoice };
