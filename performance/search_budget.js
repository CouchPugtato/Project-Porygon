'use strict';

const { inferenceSeed, seedTuple } = require('../tools/counterfactual_rollout');
const { WeightedWorlds } = require('./weighted_worlds');
const { InvalidBranch } = require('./rollout_pair');
const { reply } = require('./reply_mix');
const { sampledWorlds } = require('./selective_review');
const { canonical } = require('./expanded_actions');
const { InformationTree } = require('./information_tree');
const { treeBranch } = require('./tree_branch');

function limits({ width, worlds, depth, responses = 1, continuations = 1, branches, turns }) {
    const settings = { width, worlds, depth, responses, continuations, branches, turns };
    if (!Object.values(settings).every(value => Number.isSafeInteger(value) && value > 0) ||
        width < 2 || width > 64 || worlds > 64 || responses > 4 || continuations > 16 ||
        depth > 32 || branches > 4096 || turns > 16384) throw Error('invalid search budget');
    return Object.freeze(settings);
}

function compare(rows, commands) {
    const total = rows.reduce((sum, row) => sum + row.weight, 0);
    if (!(total > 0)) throw new InvalidBranch('missing paired outcomes');
    const effective = total ** 2 / rows.reduce((sum, row) => sum + row.weight ** 2, 0);
    if (effective < Math.min(2.5, rows.length * 0.6)) throw new InvalidBranch('concentrated evidence');
    return commands.map((command, index) => {
        const mean = rows.reduce((sum, row) => sum + row.weight * row.scores[index], 0) / total;
        const gain = rows.reduce((sum, row) => sum + row.weight * (row.scores[index] - row.scores[0]), 0) / total;
        const variance = rows.reduce((sum, row) => sum + row.weight *
            (row.scores[index] - row.scores[0] - gain) ** 2, 0) / total;
        return { command, mean, gain, error: Math.sqrt(variance / Math.max(1, effective - 1)) };
    }).sort((left, right) => right.mean - left.mean);
}

function survivors(ranking, played, width) {
    const competitors = ranking.filter(row => row.command !== played);
    const leading = competitors.shift();
    competitors.sort((left, right) => right.mean + right.error - left.mean - left.error);
    return [played, leading.command, ...competitors.slice(0, width - 2).map(row => row.command)];
}

function proposals(position, hints, width) {
    const [played, ...others] = position.commands;
    const legal = new Map(others.map(command => [canonical(command), command]));
    const selected = new Map([[canonical(played), played]]);
    for (const command of [...hints, ...others]) {
        const key = canonical(command);
        if (legal.has(key) && !selected.has(key)) selected.set(key, legal.get(key));
    }
    return [...selected.values()].slice(0, width);
}

function scenarios(settings, offset = 0) {
    const draws = [];
    for (let world = 0; world < settings.worlds; world++) {
        for (let response = 0; response < settings.responses; response++) {
            for (let repeat = 0; repeat < settings.continuations; repeat++) {
                draws.push({ world: world + offset, response: (world + response) % 4, repeat });
            }
        }
    }
    return draws;
}

function searchSession(runners, pool, view, seed, check, history = null) {
    if (!runners.length) throw Error('missing search workers');
    const groups = new Map();
    const cache = new Map();
    let retained = 0;
    function worldAt(index) {
        const group = Math.floor(index / 8);
        if (!groups.has(group)) {
            const draw = inferenceSeed(seed, group, 301);
            if (!history) groups.set(group, sampledWorlds(pool, view, draw));
            else {
                const beliefs = new WeightedWorlds(pool, seedTuple(draw, 0, 219));
                beliefs.worlds = history.get(group) ?? [];
                const stats = beliefs.update(view, Infinity);
                history.delete(group);
                if (beliefs.worlds.length !== 8 || stats.effective < 4) throw new InvalidBranch('weak evidence');
                retained += stats.retained;
                groups.set(group, beliefs.worlds);
                history.set(group, beliefs.worlds.map(({ sets, weight }) => ({ sets, weight })));
            }
        }
        return groups.get(group)[index % 8];
    }

    async function sample(commands, draws, depth, tree, work, revisit, responsePolicy) {
        const rows = draws.map(draw => ({ weight: worldAt(draw.world).weight, scores: [], replies: [], paths: [] }));
        const jobs = draws.flatMap((draw, index) => commands.map((command, slot) => ({ draw, index, slot, command })));
        async function simulate(runner, { draw, index, slot, command }) {
            const { world, response, repeat } = draw;
            const key = [world, response, repeat, depth, command, Boolean(revisit)].join(':');
            const scenarioSeed = inferenceSeed(seed, world * 16 + repeat, 302);
            const row = rows[index];
            let result = tree ? null : cache.get(key);
            if (!result) {
                const previous = { response: runner.response, horizon: runner.horizon, extend: runner.extend, record: runner.record };
                try {
                    const path = tree?.simulation();
                    runner.horizon = depth;
                    runner.extend = false;
                    runner.record = { cacheHits: 0 };

                    const position = worldAt(world).position;
                    const firstSeed = revisit ? inferenceSeed(seed, world * 16, 302) : scenarioSeed;
                    runner.response = responsePolicy ? responsePolicy(draw, firstSeed) : reply(response, firstSeed);
                    result = path || revisit ? await treeBranch(runner, position, view.side, command, firstSeed, path, scenarioSeed)
                        : await runner.branch(position, view.side, command, scenarioSeed);
                    if (!Number.isFinite(result.score) || result.score < 0 || result.score > 1)
                        throw new InvalidBranch('invalid search score');
                    if (tree) row.paths.push({ path, score: result.score });
                    else cache.set(key, result);
                } finally {
                    Object.assign(runner, previous);
                }
            } else work.hits++;
            row.scores[slot] = result.score;
            row.replies[slot] = result.reply;
        }
        for (let first = 0; first < jobs.length; first += runners.length) {
            await check();
            const batch = jobs.slice(first, first + runners.length);
            const results = await Promise.allSettled(batch.map((job, lane) => simulate(runners[lane], job)));
            const failures = results.filter(result => result.status === 'rejected');
            if (failures.length) throw (failures.find(result => !(result.reason instanceof InvalidBranch)) ?? failures[0]).reason;
            for (const row of new Set(batch.map(job => rows[job.index]))) {
                for (const { path, score } of row.paths) path.backup(score);
                row.paths.length = 0;
            }
        }
        if (rows.some(row => new Set(row.replies).size !== 1)) throw Error('root action leaked to opponent');
        return rows;
    }

    async function search(position, plan, tree = plan.tree ? new InformationTree() : null) {
        if (!plan.stages?.length || position.view !== view) throw Error('invalid search position');
        const work = { branches: 0, turns: 0, hits: 0, stages: [] };
        const hints = tree?.advance(view) ?? [];
        const played = position.commands[0];
        let commands = proposals(position, hints, plan.stages[0].width);
        let ranking, offset = 0;
        const learnedReply = plan.replyModel ?
            require('./response_search').responsePolicy(view, seed, plan.replyModel, plan.adaptStyle) : null;
        if (commands.length < 2) throw new InvalidBranch('no alternative');
        for (const stage of plan.stages) {
            const settings = limits({ ...stage, branches: plan.branches, turns: plan.turns });
            if (ranking) commands = survivors(ranking, played, settings.width);
            const draws = scenarios(settings, plan.independent ? offset : 0);
            const branches = commands.length * draws.length;
            const leader = ranking?.[0];
            const margin = leader && leader.mean - ranking[1].mean;
            const confident = leader && margin > 0.08 + leader.error + ranking[1].error;
            const committed = ranking?.slice(0, 2).some(row => /switch |terastallize/.test(row.command));
            const shorten = plan.adaptive && !position.critical && !committed && confident;
            const depth = shorten ? Math.max(1, Math.floor(settings.depth / 2)) : settings.depth;
            if (branches + work.branches > plan.branches || branches * depth + work.turns > plan.turns)
                throw Error('search exceeds budget');
            work.branches += branches;
            work.turns += branches * depth;
            const rows = await sample(commands, draws, depth, tree, work, plan.revisit, learnedReply);
            const groups = Object.values(Object.groupBy(rows, (_, index) => draws[index].world));
            const grouped = groups.map(group => ({
                weight: group[0].weight, scores: commands.map((_, index) =>
                    group.reduce((sum, row) => sum + row.scores[index], 0) / group.length)
            }));
            ranking = compare(grouped, commands);
            work.stages.push({ width: commands.length, depth, draws: rows.length });
            if (stage === plan.stages.at(-1) && plan.responseRisk !== undefined) {
                const decision = require('./response_search').mixedChoice(groups, plan.responseRisk, seed, plan.threshold ?? 0.04);
                return { ...decision, choice: commands[Number(decision.change)], work };
            }
            offset += settings.worlds;
        }
        const best = ranking[0];
        const change = best.gain > (plan.threshold ?? 0.04) + 0.5 * best.error;
        return { choice: change ? best.command : played, gain: best.gain, error: best.error, work,
            hits: tree?.hits ?? 0, reused: hints.length, retained };
    }
    return search;
}

module.exports = { limits, scenarios, survivors, compare, searchSession };

