'use strict';

const { reviewer } = require('./depth_review');
const { candidates, order } = require('./decision_audit');
const { canonical } = require('./expanded_actions');
const { Field, decide } = require('./defense');
const { endgame, reply } = require('./reply_mix');
const { InvalidBranch } = require('./rollout_pair');
const { inferenceSeed } = require('../tools/counterfactual_rollout');
const { features } = require('./strategic_features');
const { predict } = require('./strategic_value');
const { eligibility, search } = require('./endgame_matrix');
const { digest } = require('../tools/entity_trial');

class StrategicLeaf {
    constructor(network, model) {
        this.network = network;
        this.model = model;
        this.cache = new Map();
    }

    async evaluate(view) {
        const key = digest([view.side, view.request, view.log]);
        if (this.cache.has(key)) return { ...this.cache.get(key), cached: true };
        const snapshot = features(view, this.network);
        const score = predict(this.model, snapshot);
        const pressure = snapshot.baseline;
        const unstable = pressure[11] + pressure[21] + pressure[15] + pressure[25] > 0;
        const result = { score, unstable, cached: false };
        if (this.cache.size >= 256) this.cache.clear();
        this.cache.set(key, result);
        return result;
    }

    async close() {}
}

function trackActions(agent, config, model) {
    const receive = agent.receive.bind(agent);
    agent.receive = async (...args) => {
        const message = await receive(...args);
        if (message.type === 'action') config.actionMessage = message;
        return message;
    };
    if (model) {
        for (const runner of agent.runners) {
            if (runner.leaf?.encoder) throw Error('incompatible leaf encoder');
            runner.leaf = new StrategicLeaf(config.net, model);
        }
    }
}

function alternatives(view, record, message, context, played) {
    const board = new Field();
    for (const line of view.log) if (line) board.event(line);
    const defense = decide(board, view.request, message, context.data, 'defense');
    const teacher = defense?.index >= 0 ? message.options[defense.index].command : message.command;
    const detail = { raw: message.command, teacher, played };
    return candidates(view, { ...record, detail }, message, context);
}

function broaden(played, pool, simulated = [], width = 6) {
    const available = new Map();
    const alreadySearched = new Set(simulated.map(canonical));
    const include = command => {
        if (command && !available.has(canonical(command))) available.set(canonical(command), command);
    };
    include(played);
    const kinds = new Set();
    for (const candidate of pool.pool) {
        if (alreadySearched.has(canonical(candidate.command)) || kinds.has(candidate.kind)) continue;
        include(candidate.command);
        kinds.add(candidate.kind);
    }
    for (const command of pool.commands) if (!alreadySearched.has(canonical(command))) include(command);
    for (const command of pool.native) include(command);
    return [...available.values()].slice(0, width);
}

async function compareBatch(runners, worlds, view, commands, seed, offset, depth, deadline, check) {
    const rows = [];
    for (let start = 0; start < 4; start += runners.length) {
        await check();
        if (performance.now() >= deadline) throw new InvalidBranch('strategic deadline');
        const tasks = runners.slice(0, 4 - start).map(async (runner, index) => {
            const worldIndex = start + index;
            const world = worlds[offset + worldIndex];
            const rolloutSeed = inferenceSeed(seed, offset + worldIndex, 29);
            runner.response = reply(worldIndex + Number(offset > 0), rolloutSeed);
            runner.horizon = depth;
            runner.extend = false;
            const result = await runner.matched(world, { view, commands }, rolloutSeed, Boolean(worldIndex % 2));
            return { scores: result.scores, weight: world.weight };
        });
        const results = await Promise.allSettled(tasks);
        const failed = results.filter(result => result.status === 'rejected');
        if (failed.length) throw (failed.find(result => !(result.reason instanceof InvalidBranch)) ?? failed[0]).reason;
        rows.push(...results.map(result => result.value));
    }
    if (performance.now() > deadline) throw new InvalidBranch('strategic deadline');
    const total = rows.reduce((sum, row) => sum + row.weight, 0);
    if (total ** 2 < 3 * rows.reduce((sum, row) => sum + row.weight ** 2, 0))
        throw new InvalidBranch('weak confirmation');
    const ranking = order(rows, commands);
    return { ranking, rows };
}

async function expand(runners, worlds, view, commands, seed, deadline, check, matrix) {
    const played = commands[0];
    const late = endgame(view);
    const evidence = { choice: played, branches: 0, candidates: commands.length, late, matrix };
    let alternative;
    if (matrix) {
        const result = await search(runners, worlds, view, commands, seed, deadline, check);
        Object.assign(evidence, { matrixResult: result, branches: result.branches });
        if (result.choice === played) return evidence;
        alternative = result.choice;
    } else {
        const { ranking } = await compareBatch(runners, worlds, view, commands, seed, 0, 2, deadline, check);
        evidence.branches = commands.length * 4;
        evidence.screenGap = ranking[0].value - ranking.find(candidate => candidate.command === played).value;
        if (evidence.screenGap < 0.015) return evidence;
        alternative = ranking[0].command;
    }
    const pair = [played, alternative];
    const depth = late ? 6 : evidence.screenGap < 0.07 ? 5 : 4;
    const confirmation = await compareBatch(runners, worlds, view, pair, seed, 4, depth, deadline, check);
    evidence.branches += 8;
    const [winner, runnerUp] = confirmation.ranking;
    evidence.confirmationGap = (winner.value - runnerUp.value) * (winner.command === played ? -1 : 1);
    if (evidence.confirmationGap >= 0.05) evidence.choice = alternative;
    return evidence;
}

function beginSearch(context, pool, config, settings) {
    const championReview = reviewer(pool, settings);
    const useMatrix = settings.strategy === 'matrix';
    let middleReviews = 0, lateReviews = 0;
    config.reviewWorlds = null;
    config.endgame = view => endgame(view) || (view.turn >= 4 && middleReviews < 2);
    config.review = async (runners, view, options, live, deadline, record, original) => {
        const late = endgame(view);
        const incumbent = record.eligible || late
            ? await championReview(runners, view, options, live, deadline, record, original) : original;
        if (record.review || view.phase !== 'move' || !late && view.turn < 4 ||
            (late ? lateReviews >= 1 : middleReviews >= 2) || deadline - performance.now() < 600 ||
            live.reviewWorlds?.view !== view || live.reviewWorlds.worlds.length !== 8 ||
            record.update.effective < 4) return incumbent;
        const played = options.commands[incumbent];
        const proposals = alternatives(view, record, live.actionMessage, context, played);
        const matrix = useMatrix && late && eligibility(view).compact;
        const commands = matrix
            ? [played, ...proposals.commands.slice(1), ...proposals.native]
            : broaden(played, proposals, record.simulated, late ? 5 : 6);
        if (commands.length < 2) return incumbent;
        if (late) lateReviews++;
        else middleReviews++;
        const started = performance.now();
        const seed = inferenceSeed(live.seed, record.index, 88);
        record.cacheHits ??= 0;
        for (const runner of runners) runner.record = record;
        const review = record.review = { played, late, strategic: true, matrix, branches: 0, reason: 'pending' };
        try {
            const result = await expand(runners, live.reviewWorlds.worlds, view, commands, seed,
                live.fixedWork ? Infinity : Math.min(deadline, started + 1250), live.check, matrix);
            Object.assign(review, result);
            review.reason = result.choice === played ? 'incumbent preferred' : 'changed';
            if (result.choice === played) return incumbent;
            if (!options.commands.includes(result.choice)) options.commands.push(result.choice);
            return options.commands.indexOf(result.choice);
        } catch (error) {
            if (!(error instanceof InvalidBranch)) throw error;
            review.reason = error.message;
            return incumbent;
        } finally {
            review.elapsedMs = performance.now() - started;
        }
    };
}

module.exports = { StrategicLeaf, trackActions, broaden, expand, beginSearch };
