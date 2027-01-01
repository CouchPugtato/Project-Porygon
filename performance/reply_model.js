'use strict';

const { Dex } = require('../external/pokemon-showdown/dist/sim');
const { flags } = require('./opponent_policy');

function roles(command) {
    const parts = command.split(',').map(part => part.split(' '));
    const attack = parts.some(([name]) => {
        const move = Dex.moves.get(name);
        return move.exists && move.category !== 'Status';
    });
    return [...Object.values(flags(command)), parts.some(part => part[1] === '1'),
        parts.some(part => part[1] === '2'), attack].map(Number);
}

function inputs(action, adaptive = true) {
    const features = action.x.concat(roles(action.command).slice(5));
    if (features.length !== 23 || !features.every(Number.isFinite)) throw Error('invalid reply features');
    if (!adaptive) features.fill(0, 14, 19);
    return features;
}

function targets(actions, observed) {
    const observedRoles = roles(observed);
    const similarity = actions.map(action => {
        const distance = roles(action.command).reduce((sum, value, index) =>
            sum + Number(value !== observedRoles[index]), 0);
        return Math.exp(-1.5 * distance);
    });
    const total = similarity.reduce((sum, weight) => sum + weight, 0);
    const matches = actions.filter(action => action.command === observed).length;
    const exact = matches ? 0.8 : 0;
    return similarity.map((weight, index) => (1 - exact) * weight / total +
        (actions[index].command === observed ? exact / matches : 0));
}

function distribution(actions, model, adaptive = true) {
    const scores = actionScores(actions.map(action => inputs(action, adaptive)), model);
    const maximum = Math.max(...scores);
    const mass = scores.map(score => Math.exp(score - maximum));
    const total = mass.reduce((sum, value) => sum + value, 0);
    if (!(total > 0)) throw Error('invalid reply probabilities');
    return mass.map(value => value / total);
}

function actionScores(vectors, model) {
    const { weights, temperature } = model;
    if (weights?.length !== 300 || !(temperature > 0) || !vectors.length) throw Error('invalid reply model');
    return vectors.map(features => {
        if (features.length !== 23 || !features.every(Number.isFinite)) throw Error('invalid action vector');
        let score = 0;
        for (let offset = 0; offset < weights.length; offset += 25) {
            let activation = weights[offset + 23];
            for (let index = 0; index < features.length; index++)
                activation += weights[offset + index] * features[index];
            score += Math.tanh(activation) * weights[offset + 24];
        }
        return score / temperature;
    });
}

module.exports = { roles, inputs, targets, distribution, actionScores };
