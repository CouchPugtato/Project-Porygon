'use strict';

const { Branches } = require('./live_search');
const { Leaf } = require('./strategy_leaf');
const { InvalidBranch } = require('./rollout_pair');
const { sampleWorlds } = require('./strategic_audit');
const { order } = require('./decision_audit');
const { reply } = require('./reply_mix');
const { verified } = require('./native');
const { directory: positions } = require('./candidate_positions');
const { digest } = require('../tools/entity_trial');
const { inferenceSeed } = require('../tools/counterfactual_rollout');

const directory = 'models/diagnostics/run_0596_candidate_rankings';

async function evaluate(context, draw, collectionId, check) {
    const saved = await verified(positions + '/' + draw.i + '.json');
    if (saved.id !== collectionId || digest(saved.draw) !== digest(draw)) throw Error('unexpected candidate position');
    const { commands, record, view } = saved.result;
    if (commands[0] !== record.detail.played) throw Error('missing played action');
    const parent = context.ctx.parents[draw.lane];
    const runner = new Branches(parent, context.ctx.data);
    runner.record = { cacheHits: 0 };
    runner.leaf = new Leaf(parent, context.ctx.config.net);
    async function rank(actions, panel, depth) {
        const worlds = sampleWorlds(context.policy.pool, view, draw.seed, panel);
        runner.horizon = depth;
        const samples = [];
        for (const [index, world] of worlds.entries()) {
            await check();
            const seed = inferenceSeed(draw.seed, panel * 8 + index, 9);
            runner.response = reply(index + panel, seed);
            const result = await runner.matched(world, { view, commands: actions }, seed, Boolean(index % 2));
            samples.push({ weight: world.weight, scores: result.scores });
        }
        const ranking = order(samples, actions);
        if (!ranking.every(row => Number.isFinite(row.value))) throw Error('invalid action value');
        return ranking;
    }
    try {
        await runner.leaf.start();
        const screen = await rank(commands, 0, 2);
        const played = commands[0];
        const alternatives = screen.filter(row => row.command !== played).slice(0, 3);
        const review = await rank([played, ...alternatives.map(row => row.command)], 1, 4);
        const alternative = review.find(row => row.command !== played);
        const gap = alternative.value - review.find(row => row.command === played).value;
        const gains = [];
        for (const panel of [2, 3]) {
            const pair = await rank([played, alternative.command], panel, Infinity);
            gains.push((pair[0].value - pair[1].value) * (pair[0].command === played ? -1 : 1));
        }
        return { screen, review, gap, gains, alternative: alternative.command };
    } catch (error) {
        if (!(error instanceof InvalidBranch)) throw error;
        return { invalid: error.message };
    } finally {
        await Promise.all([runner.close(), runner.leaf.close()]);
    }
}

module.exports = { directory, evaluate };
