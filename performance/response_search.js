'use strict';

const { restorePosition, playerObservation } = require('../tools/position_simulator');
const { digest } = require('../tools/entity_trial');
const { verified } = require('./native');
const { profile, options, distribution } = require('./opponent_policy');
const { decide } = require('./defense');
const { screen } = require('./expanded_actions');
const { InvalidBranch } = require('./rollout_pair');

const variants = ['mirror', 'consensus', 'blend'];
const forecastId = 'ae9eb804300a5ac241114d27d2d3c289ea93daf5c33e02a31ecf29638b9fe8e9';

async function forecast() {
    const candidate = await verified('models/diagnostics/run_0583_opponent_samples/candidate.json');
    if (digest(candidate) !== forecastId || !candidate.validation.passed) throw Error('different public response forecast');
    return candidate.model;
}

function strategy(variant, previous) {
    if (!variants.includes(variant)) throw Error('unknown response strategy');
    if (variant !== 'blend') return variant;
    if (previous === 'attack') return 'mirror';
    if (previous === 'raw') return 'consensus';
    return 'original';
}

function simulatedView(world, side) {
    if (world.position?.origin !== 'belief-sample') throw Error('only sampled positions may enter response search');
    const battle = restorePosition(world.position, { mode: 'sample', seed: [1, 2, 3, 4] });
    try { return playerObservation(battle, side === 'p1' ? 'p2' : 'p1'); }
    finally { battle.destroy(); }
}

function tactical(view, board, request, message, data, model) {
    const defensive = decide(board, request, message, data, 'defense')?.index ?? -1;
    const teacher = defensive < 0 ? message.command : message.options[defensive].command;
    if (teacher === message.command) return defensive;
    const pool = screen(view, message, [message.command, teacher], data, model);
    if (!pool) return defensive;
    const winner = pool.scores.reduce((best, value, index) => value > pool.scores[best] ? index : best, 1);
    return message.options.findIndex(option => option.command === pool.commands[winner]);
}

function sharedResponse(select) {
    const choices = new Map();
    return (board, request, message, data) => {
        const key = digest(request);
        let choice = choices.get(key);
        if (!choice) {
            const index = select(board, request, message, data);
            const action = index === -1 ? message : message.options[index];
            if (!action) throw new InvalidBranch('missing predicted action');
            choice = { index, command: action.command };
            choices.set(key, choice);
        }
        const current = choice.index === -1 ? message : message.options[choice.index];
        if (current?.command !== choice.command) throw new InvalidBranch('inconsistent opponent projection');
        return choice.index;
    };
}

function attach(agent, variant, model) {
    const histories = new WeakMap();
    const views = new WeakMap();
    const stats = { mirror: 0, consensus: 0, original: 0 };
    for (const runner of agent.runners) {
        const matched = runner.matched.bind(runner);
        runner.matched = async (world, position, seed, ...rest) => {
            if (world.position?.origin !== 'belief-sample') throw Error('diagnostic state forbidden');
            const previous = runner.response;
            const mode = strategy(variant, previous);
            stats[mode]++;
            if (mode === 'original') return matched(world, position, seed, ...rest);
            const view = position.view;
            runner.response = sharedResponse((board, request, message, data) => {
                if (mode === 'mirror') {
                    if (!views.has(world)) views.set(world, simulatedView(world, view.side));
                    return tactical({ ...views.get(world), request }, board, request, message, data, agent.model);
                }
                if (!histories.has(view)) histories.set(view, profile(view));
                const actions = options(board, request, message, data, histories.get(view), 0, seed);
                const probabilities = distribution(actions, model);
                return actions[probabilities.indexOf(Math.max(...probabilities))].i;
            });
            try { return await matched(world, position, seed, ...rest); }
            finally { runner.response = previous; }
        };
    }
    return stats;
}

module.exports = { variants, forecastId, forecast, strategy, simulatedView, sharedResponse, attach };
