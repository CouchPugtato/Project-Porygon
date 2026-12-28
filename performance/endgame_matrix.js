'use strict';

const { inferenceSeed } = require('../tools/counterfactual_rollout');
const { decisionActions, UnsupportedPlannerRequest } = require('../tools/planner_actions');
const { canonical } = require('./expanded_actions');
const { decide } = require('./defense');
const { InvalidBranch } = require('./rollout_pair');
const { endgame } = require('./reply_mix');

function normalize(regrets) {
    const positive = regrets.map(regret => Math.max(0, regret));
    const total = positive.reduce((sum, regret) => sum + regret, 0);
    return positive.map(regret => total ? regret / total : 1 / regrets.length);
}

function dot(left, right) {
    return left.reduce((total, value, index) => total + value * right[index], 0);
}

function solve(worlds, iterations = 128) {
    const size = worlds[0]?.payoffs.length;
    if (!size || !iterations || worlds.some(world => !(world.weight > 0) ||
        world.payoffs.length !== size || !world.payoffs[0].length ||
        world.payoffs.some(row => row.length !== world.payoffs[0].length ||
            row.some(score => !Number.isFinite(score) || score < 0 || score > 1)))) throw Error('invalid payoff matrix');
    const total = worlds.reduce((sum, world) => sum + world.weight, 0);
    const regrets = Array(size).fill(0);
    const average = regrets.slice();
    const opponentRegrets = worlds.map(world => world.payoffs[0].map(() => 0));
    const opponentAverage = opponentRegrets.map(row => row.slice());
    for (let step = 0; step < iterations; step++) {
        const strategy = normalize(regrets);
        const values = Array(size).fill(0);
        for (const [worldIndex, world] of worlds.entries()) {
            const response = normalize(opponentRegrets[worldIndex]);
            const replyValues = response.map((_, column) => dot(strategy, world.payoffs.map(row => row[column])));
            const expected = dot(response, replyValues);
            response.forEach((probability, column) => {
                opponentAverage[worldIndex][column] += probability / iterations;
                opponentRegrets[worldIndex][column] += expected - replyValues[column];
            });
            world.payoffs.forEach((row, index) => {
                values[index] += world.weight * dot(row, response) / total;
            });
        }
        const expected = dot(strategy, values);
        strategy.forEach((probability, index) => {
            average[index] += probability / iterations;
            regrets[index] += values[index] - expected;
        });
    }
    const lowerBound = strategy => worlds.reduce((sum, world) => {
        const columns = world.payoffs[0].map((_, column) => dot(strategy, world.payoffs.map(row => row[column])));
        return sum + world.weight * Math.min(...columns) / total;
    }, 0);
    const values = average.map((_, action) => worlds.reduce((sum, world, index) =>
        sum + world.weight * dot(world.payoffs[action], opponentAverage[index]) / total, 0));
    const lower = lowerBound(average);
    const incumbent = lowerBound(average.map((_, index) => Number(index === 0)));
    return { strategy: average, lower, incumbent, exploitability: Math.max(...values) - lower };
}

function actionKey(command) {
    return canonical(command).split(/,\s*/).filter(part => part !== 'pass').join(',');
}

function coversLegalActions(view, commands) {
    try {
        const covered = new Set(commands.map(actionKey));
        const choices = decisionActions(view).turns;
        return choices.length > 0 && choices.every(choice => covered.has(actionKey(choice.command)));
    } catch (error) {
        if (error instanceof UnsupportedPlannerRequest) return false;
        throw error;
    }
}

function shortlist(commands, limit) {
    const unique = [...new Map(commands.map(command => [canonical(command), command])).values()];
    if (unique.length <= limit) return unique;
    const chosen = new Set(unique.slice(0, Math.max(2, limit - 2)));
    for (const marker of ['terastallize', 'switch']) {
        const choice = unique.find(command => command.includes(marker));
        if (choice) chosen.add(choice);
    }
    return [...new Set([...chosen, ...unique])].slice(0, limit);
}

function eligibility(view) {
    if (view.phase !== 'move' || !endgame(view)) return null;
    const remaining = view.request.side.pokemon.filter(member => !member.condition.endsWith('fnt')).length;
    const fainted = new Set();
    const revealed = new Set();
    for (const event of view.log) {
        const [, type, actor = ''] = event.split('|');
        if (!/^p[12][ab]: /.test(actor) || actor.startsWith(view.side)) continue;
        if (type === 'faint') fainted.add(actor.slice(5));
        if (type === 'switch' || type === 'drag') revealed.add(actor.slice(5));
    }
    const opponents = 6 - fainted.size;
    return { remaining, opponents, revealed: revealed.size, compact: remaining <= 2 && opponents <= 2,
        tera: view.request.active.some(slot => slot?.canTerastallize) };
}

function responseTable(limit) {
    let choices;
    let complete = false;
    function select(column) {
        return (board, request, message, data) => {
            if (!choices) {
                const defense = decide(board, request, message, data, 'defense')?.index ?? -1;
                const attack = decide(board, request, message, data, 'attack')?.index ?? -1;
                const commandAt = index => (index < 0 ? message : message.options[index]).command;
                const commands = [commandAt(defense), commandAt(attack), message.command,
                    ...message.options.map(option => option.command)];
                choices = shortlist(commands, limit);
                complete = new Set(commands.map(canonical)).size === choices.length;
            }
            const command = choices[column];
            if (message.command === command) return -1;
            const index = message.options.findIndex(option => option.command === command);
            if (index < 0) throw new InvalidBranch('unstable reply list');
            return index;
        };
    }
    return { select, count: () => choices?.length ?? 1, complete: () => complete };
}

async function matrix(runner, world, view, commands, seed, depth, deadline, check) {
    const replies = responseTable(Math.min(5, Math.floor(12 / commands.length)));
    const payoffs = [];
    const terminal = [];
    runner.extend = false;
    runner.horizon = depth;
    for (const command of commands) {
        const row = [], finished = [];
        for (let column = 0; column < replies.count(); column++) {
            if (performance.now() >= deadline) throw new InvalidBranch('matrix deadline');
            if (column === 0) await check();
            runner.response = replies.select(column);
            const evaluator = runner.leaf;
            let reachedHorizon = false;
            if (!evaluator) throw Error('endgame evaluator required');
            runner.leaf = { evaluate(nextView) {
                reachedHorizon = true;
                return evaluator.evaluate(nextView);
            } };
            let result;
            try {
                result = await runner.branch(world.position, view.side, command, seed);
            } finally {
                runner.leaf = evaluator;
            }
            if (!result.reply) throw new InvalidBranch('missing matrix reply');
            row.push(result.score);
            finished.push(!reachedHorizon);
        }
        payoffs.push(row);
        terminal.push(finished);
    }
    return { payoffs, terminal, weight: world.weight, complete: replies.complete() };
}

async function search(runners, worlds, view, candidates, seed, deadline, check) {
    const state = eligibility(view);
    if (!state || worlds.length < 4 || candidates.length < 2) throw new InvalidBranch('unsupported endgame');
    const commands = shortlist(candidates, state.compact ? 6 : 4);
    if (commands.length < 2) throw new InvalidBranch('single option');
    const depth = state.compact && commands.length <= 3 ? 8 : state.compact ? 5 : 3;
    const panels = [];
    for (let offset = 0; offset < 4; offset += runners.length) {
        const tasks = runners.slice(0, 4 - offset).map((runner, index) => {
            const worldIndex = offset + index;
            return matrix(runner, worlds[worldIndex], view, commands,
                inferenceSeed(seed, worldIndex, 19), depth, deadline, check);
        });
        const results = await Promise.allSettled(tasks);
        const rejected = results.filter(result => result.status === 'rejected');
        if (rejected.length) throw (rejected.find(result => !(result.reason instanceof InvalidBranch)) ?? rejected[0]).reason;
        panels.push(...results.map(result => result.value));
    }
    if (performance.now() >= deadline) throw new InvalidBranch('matrix deadline');
    const totalWeight = panels.reduce((sum, panel) => sum + panel.weight, 0);
    const effective = totalWeight ** 2 / panels.reduce((sum, panel) => sum + panel.weight ** 2, 0);
    if (effective < 3) throw new InvalidBranch('weak matrix evidence');
    const solution = solve(panels);
    const sampledWin = commands.findIndex((_, index) => panels.every(panel =>
        panel.complete && panel.payoffs[index].every((score, column) => score === 1 && panel.terminal[index][column])));
    const branches = panels.reduce((sum, panel) => sum + commands.length * panel.payoffs[0].length, 0);
    const terminal = panels.reduce((sum, panel) => sum + panel.terminal.flat().filter(Boolean).length, 0);
    let choice = 0;
    if (sampledWin >= 0) choice = sampledWin;
    else if (solution.lower > solution.incumbent + 0.08 && solution.exploitability < 0.06) {
        let quantile = inferenceSeed(seed, 0, 20) / 2147483648;
        for (const [index, probability] of solution.strategy.entries()) {
            quantile -= probability;
            if (quantile < 0) { choice = index; break; }
        }
    }
    return { ...solution, state, depth, branches, terminal, effective, commands,
        exhaustive: coversLegalActions(view, commands), repliesCovered: panels.every(panel => panel.complete),
        sampledWin, choice: commands[choice] };
}

module.exports = { solve, eligibility, shortlist, search, coversLegalActions };
