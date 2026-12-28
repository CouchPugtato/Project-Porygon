'use strict';

const { load } = require('./champions');
const { Branches } = require('./live_search');
const { Leaf } = require('./strategy_leaf');
const { WeightedWorlds } = require('./weighted_worlds');
const { InvalidBranch } = require('./rollout_pair');
const { order } = require('./decision_audit');
const { reply } = require('./reply_mix');
const { features } = require('./strategic_features');
const positions = require('./strategic_positions');
const { stage } = require('./opponent_games');
const { freeze } = require('./matched_scale');
const { verified } = require('./native');
const { digest } = require('../tools/entity_trial');
const { inferenceSeed, seedTuple } = require('../tools/counterfactual_rollout');
const { hashFile } = require('../tools/tactical_teacher_smoke');

const directory = 'models/diagnostics/run_0588_strategic_reference';

function sampleWorlds(pool, view, seed, panelIndex) {
    const beliefs = new WeightedWorlds(pool, seedTuple(seed, panelIndex, 8));
    const stats = beliefs.update(view, performance.now() + 2000);
    if (beliefs.worlds.length !== 8 || stats.effective < 4) throw new InvalidBranch('weak evidence');
    return beliefs.worlds;
}

function configureReply(runner, seed, panelIndex, worldIndex) {
    const rolloutSeed = inferenceSeed(seed, panelIndex * 8 + worldIndex, 9);
    runner.response = reply(worldIndex + panelIndex, rolloutSeed);
    return rolloutSeed;
}

async function rank(runner, context, position, commands, panelIndex, depth, check) {
    const { view, seed } = position;
    const worlds = sampleWorlds(context.policy.pool, view, seed, panelIndex);
    runner.horizon = depth;
    const rows = [];
    for (const [worldIndex, world] of worlds.entries()) {
        await check();
        const rolloutSeed = configureReply(runner, seed, panelIndex, worldIndex);
        const result = await runner.matched(world, { view, commands }, rolloutSeed, Boolean(worldIndex % 2));
        rows.push({ weight: world.weight, scores: result.scores, reply: result.reply });
    }
    return { ranking: order(rows, commands), commands, rows };
}

async function finishPair(runner, context, position, pair, panelIndex, check) {
    const { view, seed } = position;
    const worlds = sampleWorlds(context.policy.pool, view, seed, panelIndex);
    runner.horizon = Infinity;
    const rows = [];
    for (const [worldIndex, world] of worlds.entries()) {
        await check();
        const rolloutSeed = configureReply(runner, seed, panelIndex, worldIndex);
        const scores = [], snapshots = [], replies = [];
        for (const command of pair) {
            let snapshot = null;
            const observer = {
                inspect(nextView) {
                    if (snapshot || nextView.phase !== 'move' || nextView.turn < view.turn + 2) return;
                    snapshot = features(nextView, context.ctx.config.net);
                },
                advance() {}
            };
            const result = await runner.branch(world.position, view.side, command, rolloutSeed, observer);
            scores.push(result.score);
            snapshots.push(snapshot);
            replies.push(result.reply);
        }
        if (replies[0] !== replies[1]) throw new InvalidBranch('different opponent replies');
        rows.push({ weight: world.weight, scores, snapshots, reply: replies[0] });
    }
    const gain = rows.reduce((total, row) => total + row.weight * (row.scores[1] - row.scores[0]), 0);
    return { rows, gain };
}

async function evaluate(context, draw, sourceId, check) {
    const saved = await verified(positions.directory + '/' + draw.i + '.json');
    if (saved.id !== sourceId || digest(saved.draw) !== digest(draw)) throw Error('unexpected position');
    const { commands, record, view, phase, outcome } = saved.result;
    if (commands[0] !== record.detail.played) throw Error('missing incumbent action');
    const position = { view, seed: draw.seed };
    const parent = context.ctx.parents[draw.lane];
    const runner = new Branches(parent, context.ctx.data);
    runner.record = { cacheHits: 0 };
    runner.leaf = new Leaf(parent, context.ctx.config.net);
    const root = features(view, context.ctx.config.net);
    try {
        await runner.leaf.start();
        const screen = await rank(runner, context, position, commands, 0, 2, check);
        const finalists = [commands[0], ...screen.ranking.map(row => row.command)
            .filter(command => command !== commands[0]).slice(0, 3)];
        const review = await rank(runner, context, position, finalists, 1, 4, check);
        const alternative = review.ranking.find(row => row.command !== commands[0]);
        const gap = alternative.value - review.ranking.find(row => row.command === commands[0]).value;
        const pair = [commands[0], alternative.command];
        const confirmation = [];
        for (const panelIndex of [2, 3]) {
            confirmation.push(await finishPair(runner, context, position, pair, panelIndex, check));
        }
        return { phase, root, outcome, screen, review, pair, gap, confirmation };
    } catch (error) {
        if (!(error instanceof InvalidBranch)) throw error;
        return { phase, root, outcome, invalid: error.message };
    } finally {
        await Promise.all([runner.close(), runner.leaf.close()]);
    }
}

async function main(count) {
    const context = await load('run_0577');
    if (!Number.isInteger(count) || count < 1 || count > 1000) throw Error('invalid decision count');
    const source = await verified(positions.directory + '/report_1000.json');
    if (source.champion !== context.policy.id || source.context !== context.ctx.id) throw Error('wrong policy');
    const auditId = digest([source, await hashFile(__filename), await hashFile(require.resolve('./strategic_features'))]);
    const draws = Array.from({ length: count }, (_, index) => positions.schedule(index));
    const rows = await stage(directory, auditId, draws, (draw, check) =>
        evaluate(context, draw, source.collectionId, check));
    const invalid = {};
    for (const { result } of rows) if (result.invalid) invalid[result.invalid] = (invalid[result.invalid] ?? 0) + 1;
    const report = { auditId, source, count, valid: rows.filter(row => !row.result.invalid).length, invalid };
    await freeze(directory + '/report_' + count + '.json', report);
    console.log(report);
}

if (require.main === module) main(Number(process.argv[2] ?? 1000)).catch(error => {
    console.error(error.stack.slice(0, 1300));
    process.exitCode = 1;
});
module.exports = { directory, evaluate, sampleWorlds };
