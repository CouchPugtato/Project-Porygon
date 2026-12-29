'use strict';

const { WeightedWorlds } = require('./weighted_worlds');
const { Branches } = require('./live_search');
const { Leaf } = require('./strategy_leaf');
const { InvalidBranch } = require('./rollout_pair');
const { order } = require('./decision_audit');
const { reply } = require('./reply_mix');
const { canonical } = require('./expanded_actions');
const { estimate } = require('./rollout_report');
const { inferenceSeed, seedTuple } = require('../tools/counterfactual_rollout');

const budgets = [8, 16, 32];
const threshold = 0.05;

function proposals(played, commands) {
    const choices = new Map();
    for (const command of [played, ...commands]) {
        const key = canonical(command);
        if (!choices.has(key)) choices.set(key, command);
    }
    return [...choices.values()].slice(0, 8);
}

function worlds(pool, view, seed, panel) {
    const beliefs = new WeightedWorlds(pool, seedTuple(seed, panel, 8));
    const stats = beliefs.update(view, Infinity);
    if (beliefs.worlds.length !== 8 || stats.effective < 4) throw new InvalidBranch('weak evidence');
    return beliefs.worlds;
}

function gap(rows) {
    const mass = rows.reduce((total, row) => total + row.weight, 0);
    const gain = rows.reduce((total, row) => total + row.weight * (row.scores[1] - row.scores[0]), 0) / mass;
    if (!Number.isFinite(gain) || Math.abs(gain) > 1.000001) throw Error('invalid comparison');
    return gain;
}

async function compare(context, position, seed, check, maximum = 32) {
    const { lane, view, played, commands, phase } = position;
    const actions = proposals(played, commands);
    if (actions.length < 2) return { phase, invalid: 'no alternative' };
    if (!budgets.includes(maximum)) throw Error('unknown teacher budget');
    const parent = context.ctx.parents[lane];
    const runner = new Branches(parent, context.ctx.data);
    runner.record = { cacheHits: 0 };
    runner.leaf = new Leaf(parent, context.ctx.config.net);
    const costs = { branches: 0, turns: 0 };
    const started = performance.now();

    async function sample(options, panel, depth, count = 8) {
        const samples = worlds(context.policy.pool, view, seed, panel).slice(0, count);
        const rows = [];
        runner.horizon = depth;
        for (const [index, world] of samples.entries()) {
            await check();
            const rolloutSeed = inferenceSeed(seed, panel * 8 + index, 9);
            runner.response = reply(index + panel, rolloutSeed);
            const result = await runner.matched(world, { view, commands: options }, rolloutSeed, Boolean(index % 2));
            if (result.scores.some(score => !Number.isFinite(score) || score < 0 || score > 1))
                throw Error('invalid branch score');
            costs.branches += result.branches;
            costs.turns += result.turns.reduce((total, turn) => total + turn - view.turn, 0);
            rows.push({ weight: world.weight, scores: result.scores });
        }
        return rows;
    }

    try {
        await runner.leaf.start();
        const ranking = order(await sample(actions, 0, 2, 4), actions);
        const alternative = ranking.find(row => row.command !== played).command;
        const pair = [played, alternative];
        const reviews = {};
        const samples = [];
        for (let panel = 1; panel <= maximum / 8; panel++) {
            samples.push(...await sample(pair, panel, 4));
            if (budgets.includes(samples.length)) {
                const difference = gap(samples);
                reviews[samples.length] = { difference, changed: difference >= threshold,
                    ...costs, elapsedMs: performance.now() - started };
            }
        }
        const checks = [];
        if (Object.values(reviews).some(review => review.changed)) {
            for (const panel of [10, 11]) {
                const terminal = await sample(pair, panel, Infinity);
                if (terminal.some(row => row.scores.some(score => ![0, 0.5, 1].includes(score))))
                    throw Error('nonterminal verification');
                checks.push(gap(terminal));
            }
        }
        return { phase, played, alternative, reviews, checks, costs };
    } catch (error) {
        if (!(error instanceof InvalidBranch)) throw error;
        return { phase, invalid: error.message, costs };
    } finally {
        await Promise.all([runner.close(), runner.leaf.close()]);
    }
}

function summarize(rows, budget) {
    const valid = rows.filter(row => !row.invalid);
    if (valid.some(row => !row.reviews[budget])) throw Error('incomplete budget');
    const changed = valid.filter(row => row.reviews[budget].changed);
    if (changed.some(row => row.checks.length !== 2 || !row.checks.every(Number.isFinite)))
        throw Error('missing terminal evidence');
    const gain = row => row.reviews[budget].changed ? (row.checks[0] + row.checks[1]) / 2 : 0;
    const coverage = valid.length / rows.length;
    const benefit = estimate(changed.map(gain));
    const repeats = [0, 1].map(index => estimate(changed.map(row => row.checks[index])));
    const overall = estimate(valid.map(gain));
    const phases = {};
    for (const [phase, positions] of Object.entries(Object.groupBy(valid, row => row.phase))) {
        phases[phase] = { count: positions.length, changed: positions.filter(row => row.reviews[budget].changed).length,
            gain: estimate(positions.map(gain)) };
    }
    return { budget, attempted: rows.length, valid: valid.length, coverage, changed: changed.length,
        benefit, overall, repeats, phases,
        meanSearchMs: estimate(valid.map(row => row.reviews[budget].elapsedMs))?.value,
        meanBranches: estimate(valid.map(row => row.reviews[budget].branches))?.value,
        passed: coverage >= 0.75 && changed.length >= 120 && benefit.approximate95[0] > 0 &&
            repeats.every(panel => panel.value > 0) };
}

module.exports = { budgets, threshold, proposals, gap, compare, summarize };
