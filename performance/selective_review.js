'use strict';

const { digest } = require('../tools/entity_trial');
const { inferenceSeed, seedTuple } = require('../tools/counterfactual_rollout');
const { canonical } = require('./expanded_actions');
const { rankPairs, tacticalScorer } = require('./tactical_pairs');
const { signals } = require('./priority_search');
const { WeightedWorlds } = require('./weighted_worlds');
const { InvalidBranch } = require('./rollout_pair');
const { reply, endgame } = require('./reply_mix');
const { fromView } = require('./strategy_features');
const { value } = require('./strategy_value');
const { evaluator } = require('./expert_value');
const { order, candidates } = require('./decision_audit');
const { Branches } = require('./live_search');

function shortlist(played, commands, tactical, width = 6) {
    const choices = new Map([[canonical(played), played]]);
    const add = command => {
        if (command && choices.size < width && !choices.has(canonical(command))) choices.set(canonical(command), command);
    };
    const kinds = new Set();
    for (const candidate of tactical) {
        if (choices.size >= 3) break;
        if (!kinds.has(candidate.kind)) add(candidate.command);
        kinds.add(candidate.kind);
    }
    for (const command of commands) add(command);
    return [...choices.values()];
}

function budget(limit = 96) {
    let remaining = limit;
    return {
        get remaining() { return remaining; },
        spend(branches) {
            if (!Number.isInteger(branches) || branches <= 0 || branches > remaining) return false;
            remaining -= branches;
            return true;
        }
    };
}

function outcome(rows, risk, exposure = 0) {
    const total = rows.reduce((sum, row) => sum + row.weight, 0);
    if (!(total > 0) || rows.some(row => row.weight < 0 || row.scores.length !== 2 ||
        row.scores.some(score => !(score >= 0 && score <= 1)))) throw new InvalidBranch('invalid paired evidence');
    const average = measure => rows.reduce((sum, row) => sum + row.weight * measure(...row.scores), 0) / total;
    const gain = average((current, alternative) => alternative - current);
    const baseline = average(current => current);
    const collapse = average((current, alternative) => Number(current > 0.6 && alternative < 0.2));
    const rescue = average((current, alternative) => Number(current < 0.2 && alternative > 0.6));
    const threshold = !risk ? 0.05 : baseline >= 0.65 ? 0.05 + 0.15 * collapse + 0.025 * exposure :
        baseline <= 0.35 && rescue > 0 ? 0.025 : 0.05;
    return { gain, baseline, collapse, rescue, threshold, exposure, change: gain >= threshold };
}

async function leafScores(network, model) {
    const native = model && await evaluator(model, 1);
    const cache = new Map();
    let predictions = 0, hits = 0;
    return {
        async evaluate(view) {
            const key = digest([view.side, view.log, view.request]);
            if (cache.has(key)) {
                hits++;
                return cache.get(key);
            }
            const original = value(network, { x: fromView(view) });
            const learned = native ? (await native.predict([view]))[0] : original;
            if (!Number.isFinite(original)) throw Error('invalid position score');
            if (cache.size >= 512) cache.delete(cache.keys().next().value);
            const result = { original, learned };
            cache.set(key, result);
            predictions++;
            return result;
        },
        stats: () => ({ predictions, hits }),
        close: () => native?.close()
    };
}

function sampledWorlds(pool, view, seed) {
    const beliefs = new WeightedWorlds(pool, seedTuple(seed, 0, 219));
    const stats = beliefs.update(view, Infinity);
    if (beliefs.worlds.length !== 8 || stats.effective < 4) throw new InvalidBranch('weak evidence');
    return beliefs.worlds;
}

function simulation(runner, leaf, view, worlds, seed, check, partner) {
    const cache = new Map();
    return async function sample(commands, offset, count, depth, blend) {
        async function evaluateWorld(index, runner, leaf) {
            await check();
            const world = worlds[index];
            const rolloutSeed = inferenceSeed(seed, index, 220);
            runner.response = reply(index, rolloutSeed);
            runner.horizon = depth;
            runner.extend = false;
            const scores = [];
            let replyMove;
            for (const command of commands) {
                const key = [index, depth, command].join(':');
                if (!cache.has(key)) {
                    await check();
                    let prediction;
                    runner.leaf = { evaluate: async observation => {
                        prediction = await leaf.evaluate(observation);
                        return { score: prediction.original };
                    } };
                    const branch = await runner.branch(world.position, view.side, command, rolloutSeed);
                    cache.set(key, { reply: branch.reply, original: branch.score, learned: prediction?.learned ?? branch.score });
                }
                const result = cache.get(key);
                if (scores.length && result.reply !== replyMove) throw Error('opponent saw candidate action');
                replyMove = result.reply;
                scores.push(result.original + blend * (result.learned - result.original));
            }
            return { weight: world.weight, scores };
        }
        const rows = [];
        for (let index = offset; index < offset + count; index += partner ? 2 : 1) {
            const pending = [evaluateWorld(index, runner, leaf)];
            if (partner && index + 1 < offset + count)
                pending.push(evaluateWorld(index + 1, partner.runner, partner.leaf));
            const batch = await Promise.allSettled(pending);
            const failures = batch.filter(result => result.status === 'rejected');
            if (failures.length) throw (failures.find(result => !(result.reason instanceof InvalidBranch)) ?? failures[0]).reason;
            rows.push(...batch.map(result => result.value));
        }
        return rows;
    };
}

async function review(position, sample, profile, allowance, tactical = []) {
    const { view, record, commands } = position;
    const played = record.detail.played;
    const late = endgame(view);
    const priority = signals(view, record, { commands }, played);
    const important = late || priority.score >= 4 || priority.knockouts >= 2;
    const width = profile.adaptive && important ? 4 : 6;
    const actions = shortlist(played, commands, profile.tactical ? tactical : [], width);
    const start = allowance.remaining;
    const result = { choice: played, important, actions };
    const finish = (depth = 2) => ({ ...result, branches: start - allowance.remaining,
        turnLimit: 2 * (start - allowance.remaining) + 8 * (depth - 2) });
    if (actions.length < 2 || allowance.remaining < actions.length * 4 + 8) return finish();
    const blend = profile.blend ?? 0;
    const first = profile.adaptive && !important ? 2 : 4;
    allowance.spend(actions.length * first);
    const rows = await sample(actions, 0, first, 2, blend);
    if (first === 2) {
        const clear = rows.every(row => row.scores.slice(1).every(score => row.scores[0] >= score + 0.03));
        if (clear) return finish();
        allowance.spend(actions.length * 2);
        rows.push(...await sample(actions, 2, 2, 2, blend));
    }
    const ranked = order(rows, actions);
    const gap = ranked[0].value - ranked.find(row => row.command === played).value;
    if (gap < 0.015) return finish();
    const alternative = ranked[0].command;
    const uncertain = ranked[0].value - ranked[1].value < 0.05;
    const depth = profile.adaptive ? important && uncertain ? 6 : important || uncertain ? 4 : 3 : 4;
    allowance.spend(8);
    const confirmation = await sample([played, alternative], 4, 4, depth, blend);
    const mass = confirmation.reduce((sum, row) => sum + row.weight, 0);
    if (mass ** 2 < 2.5 * confirmation.reduce((sum, row) => sum + row.weight ** 2, 0)) return finish(depth);
    const exposed = command => Number(Boolean(tactical.find(row => row.command === command)?.exposed));
    const decision = outcome(confirmation, profile.risk, exposed(alternative) - exposed(played));
    if (decision.change) result.choice = alternative;
    return { ...finish(depth), depth, gap, uncertain, ...decision };
}

async function attachReview(agent, context, lane, profile, model) {
    const { config } = agent;
    const originalReview = config.review;
    const originalClose = agent.close.bind(agent);
    if (profile.blend && !model) throw Error('missing learned evaluator');
    const workers = [];
    try {
        for (let index = 0; index < 2; index++) workers.push({
            runner: new Branches(context.ctx.parents[lane], context.ctx.data),
            leaf: await leafScores(config.net, profile.blend ? model : null)
        });
    } catch (error) {
        await Promise.all(workers.map(worker => worker.leaf.close()));
        throw error;
    }
    const allowance = budget();
    const usage = { opening: 0, middle: 0, late: 0 };
    const scorer = profile.tactical || profile.risk ? tacticalScorer() : null;
    agent.close = () => Promise.all([originalClose(), scorer?.close(), ...workers.flatMap(worker => [worker.runner.close(), worker.leaf.close()])]);
    config.review = async (runners, view, options, live, deadline, record, original) => {
        const selected = await originalReview(runners, view, options, live, deadline, record, original);
        const played = options.commands[selected];
        const message = live.actionMessage;
        if (!played || view.phase !== 'move' || allowance.remaining < 16 || !message?.options?.length ||
            deadline - performance.now() < 450) return selected;
        const phase = endgame(view) ? 'late' : view.turn <= 3 ? 'opening' : 'middle';
        if (usage[phase] >= (phase === 'middle' ? 2 : 1)) return selected;
        const detail = { raw: message.command, teacher: record.tactical ?? played, played };
        const observed = { ...record, detail };
        const pool = candidates(view, observed, message, context.ctx);
        const priority = signals(view, observed, pool, played);
        if (profile.adaptive && phase !== 'late' && priority.score < 3 && !priority.uncertain) return selected;
        const started = performance.now();
        const stop = Math.min(deadline, started + 1200);
        const check = async () => {
            await config.check?.();
            if (performance.now() >= stop) throw new InvalidBranch('review timeout');
        };
        const seed = inferenceSeed(live.seed, record.index, 228);
        const before = allowance.remaining;
        try {
            const worlds = sampledWorlds(context.policy.pool, view, seed);
            usage[phase]++;
            const sample = simulation(workers[0].runner, workers[0].leaf, view, worlds, seed, check, workers[1]);
            const tactical = scorer ? await rankPairs(view, pool.native, scorer) : [];
            const result = await review({ view, record: observed, commands: pool.commands }, sample, profile, allowance, tactical);
            await check();
            if (!pool.native.includes(result.choice)) throw Error('illegal review choice');
            record.selective = { ...result, changed: result.choice !== played };
            if (!options.commands.includes(result.choice)) options.commands.push(result.choice);
            return options.commands.indexOf(result.choice);
        } catch (error) {
            if (!(error instanceof InvalidBranch)) throw error;
            record.selective = { invalid: error.message, branches: before - allowance.remaining };
            return selected;
        } finally {
            if (record.selective) record.selective.ms = performance.now() - started;
        }
    };
}

module.exports = { shortlist, budget, outcome, leafScores, sampledWorlds, simulation, review, rankPairs, attachReview };
