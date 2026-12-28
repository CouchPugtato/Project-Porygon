'use strict';

const { Branches } = require('./live_search');
const { Leaf } = require('./strategy_leaf');
const { sampleWorlds } = require('./strategic_audit');
const { InvalidBranch } = require('./rollout_pair');
const { Unsupported } = require('./observed_board');
const { canonical } = require('./expanded_actions');
const { order } = require('./decision_audit');
const { reply } = require('./reply_mix');
const { verified } = require('./native');
const { digest } = require('../tools/entity_trial');
const { inferenceSeed } = require('../tools/counterfactual_rollout');
const { unpack, accuracy, project, committed } = require('./ceiling_state');
const { directory: positions, scope } = require('./ceiling_positions');

const directory = 'scratch/run_0600_ceiling_audit';
const modes = ['public', 'moves', 'equipment', 'stats', 'bench', 'exact', 'deep', 'committed'];

async function evaluate(context, draw, source, check) {
    const saved = await verified(positions + '/' + draw.i + '.json');
    if (saved.id !== source || digest(saved.draw) !== digest(draw)) throw Error('different private position');
    const sample = saved.result;
    const { view, snapshot, response } = sample;
    const commands = sample.commands.slice(0, 6);
    const parent = context.ctx.parents[draw.lane];
    const runner = new Branches(parent, context.ctx.data);
    runner.record = { cacheHits: 0 };
    runner.leaf = new Leaf(parent, context.ctx.config.net);
    const report = { scope, trainingEligible: false, phase: sample.phase, choices: {}, excluded: {} };
    const knownResponse = committed(response);
    const state = JSON.parse(snapshot.state_json);
    state.strictChoices = true;
    const exact = { position: { ...snapshot, state_json: JSON.stringify(state) }, weight: 0.25 };
    async function rank(mode, worlds, actions, panel, depth, fixed) {
        const rows = [];
        for (const [index, world] of worlds.entries()) {
            await check();
            const seed = inferenceSeed(draw.seed, index + panel * 16, 25);
            runner.response = fixed ? knownResponse : reply(index, seed);
            runner.horizon = depth;
            const result = await runner.matched(world, { view, commands: actions }, seed, Boolean(index % 2));
            if (fixed && canonical(result.reply) !== canonical(response)) throw new InvalidBranch('response not held fixed');
            rows.push({ weight: world.weight, scores: result.scores, reply: canonical(result.reply) });
        }
        if (mode === 'public') {
            const expected = canonical(response);
            report.responseCovered = rows.some(row => row.reply === expected);
            report.responseMatch = rows.filter(row => row.reply === expected).length / rows.length;
        }
        const ranking = order(rows, actions);
        if (ranking.some(row => !Number.isFinite(row.value))) throw Error('nonfinite action value');
        return ranking;
    }
    try {
        const truth = unpack(sample);
        let worlds;
        try {
            worlds = sampleWorlds(context.policy.pool, view, draw.seed, 0);
            report.hidden = accuracy(view, worlds, truth);
        } catch (error) {
            if (!(error instanceof InvalidBranch)) throw error;
            report.missing = error.message;
        }
        await runner.leaf.start();
        report.choices.played = 0;
        for (const mode of modes) {
            try {
                const full = ['exact', 'deep', 'committed'].includes(mode);
                if (!full && !worlds) continue;
                const panel = full ? Array(4).fill(exact) :
                    project(view, worlds.slice(0, 4), truth, draw.seed, mode);
                const ranking = await rank(mode, panel, commands, 0, mode === 'deep' ? 6 : 2, mode === 'committed');
                const baseline = ranking.find(row => row.command === commands[0]);
                report.choices[mode] = ranking[0].value - baseline.value >= 0.025 ? commands.indexOf(ranking[0].command) : 0;
            } catch (error) {
                if (!(error instanceof InvalidBranch || error instanceof Unsupported)) throw error;
                report.excluded[mode] = error.message;
            }
        }
        const unique = [...new Set(Object.values(report.choices))];
        const actions = unique.map(index => commands[index]);
        if (actions.length > 1) {
            const ranking = await rank('outcomes', Array(8).fill(exact), actions, 1, Infinity, true);
            report.values = Object.fromEntries(ranking.map(row => [commands.indexOf(row.command), row.value]));
        } else report.values = { 0: null };
        return report;
    } catch (error) {
        if (!(error instanceof InvalidBranch || error instanceof Unsupported)) throw error;
        return { ...report, invalid: error.message };
    } finally {
        await Promise.all([runner.close(), runner.leaf.close()]);
    }
}

module.exports = { directory, modes, evaluate };
