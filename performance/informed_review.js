'use strict';

const { inferenceSeed } = require('../tools/counterfactual_rollout');
const { budget, review, sampledWorlds } = require('./selective_review');
const { tacticalScorer, rankPairs } = require('./tactical_pairs');
const { endgame } = require('./reply_mix');
const { evaluator } = require('./expert_value');
const { signals } = require('./priority_search');
const { InvalidBranch } = require('./rollout_pair');
const { candidates } = require('./decision_audit');
const { informedWorlds, visibleOpponents } = require('./empirical_beliefs');
const { pairedSearch } = require('./paired_search');
const { Branches } = require('./live_search');

function disagreement(view, worlds) {
    const active = visibleOpponents(view).filter(member => member.active_slots.length);
    if (!active.length) return 0;
    let uncertainty = 0;
    for (const member of active) {
        const builds = new Map();
        for (const world of worlds) {
            const entry = world.sets.find(candidate => candidate.key === member.key);
            if (!entry) throw new InvalidBranch('missing active opponent');
            const { moves, item, ability, teraType } = entry.set;
            const key = [item, ability, teraType, ...moves.slice().sort()].join('|');
            builds.set(key, (builds.get(key) ?? 0) + world.weight);
        }
        uncertainty += 1 - [...builds.values()].reduce((sum, mass) => sum + mass ** 2, 0);
    }
    return uncertainty / active.length;
}

async function choose(position, sample, profile, allowance, tactical, worlds) {
    if (!profile.robust) return review(position, sample, profile, allowance, tactical);
    const uncertainty = disagreement(position.view, worlds);
    const ambiguous = uncertainty >= 0.45;
    const scout = ambiguous && tactical.find(action => ['guard', 'redirect'].includes(action.kind) && !action.exposed);
    const proposals = scout ? [tactical[0], scout, ...tactical.slice(1)] : tactical;
    let losses, depthUsed;
    const robustSample = async (commands, offset, count, depth, blend) => {
        const rows = await sample(commands, offset, count, depth, blend);
        if (offset === 4) {
            losses = rows.filter(row => row.scores[1] + 0.15 < row.scores[0]).length;
            depthUsed = depth;
        }
        if (!ambiguous || offset >= 4) return rows;
        return rows.map(row => ({ ...row, scores: row.scores.map(score => score - 0.2 * Math.max(0, 0.4 - score)) }));
    };
    const result = await review(position, robustSample, profile, allowance, proposals);
    const guarded = ambiguous && losses >= 2 && result.baseline >= 0.5;
    return { ...result, uncertainty, losses, guarded, depthUsed, scout: scout?.command,
        choice: guarded ? position.record.detail.played : result.choice };
}

async function attachInformedReview(agent, context, profile, model, history) {
    const { config } = agent;
    const originalReview = config.review;
    const originalClose = agent.close.bind(agent);
    if (profile.posterior && !history) throw Error('missing observed teams');
    const primary = agent.runners[0];
    if (!primary?.leaf || primary.leaf.encoder) throw Error('expected a stateless strategic evaluator');
    while (agent.runners.length < 4) {
        const runner = new Branches(primary.model, primary.data);
        runner.leaf = primary.leaf;
        agent.runners.push(runner);
    }
    for (const runner of agent.runners) runner.leaf.cache = primary.leaf.cache;
    const predictor = await evaluator(model, 2);
    const scorer = tacticalScorer();
    const allowance = budget();
    const usage = { opening: 0, middle: 0, late: 0 };
    agent.close = () => Promise.all([originalClose(), scorer.close(), predictor.close()]);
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
        if (phase !== 'late' && priority.score < 3 && !priority.uncertain) return selected;
        const started = performance.now();
        const stop = live.fixedWork ? Infinity : Math.min(deadline, started + 1200);
        const check = async () => {
            await config.check?.();
            if (performance.now() >= stop) throw new InvalidBranch('review timeout');
        };
        const seed = inferenceSeed(live.seed, record.index, 228);
        const before = allowance.remaining;
        const metrics = {};
        try {
            let worlds;
            if (profile.posterior) {
                try {
                    const posterior = informedWorlds(history, view, seed, stop, profile.dynamic);
                    worlds = posterior.worlds;
                    metrics.comparisons = posterior.comparisons;
                    metrics.effective = posterior.effective;
                } catch (error) {
                    if (!(error instanceof InvalidBranch)) throw error;
                    metrics.fallback = error.message;
                }
            }
            if (!worlds && profile.shared && live.reviewWorlds?.view === view &&
                live.reviewWorlds.worlds.length === 8 && record.update?.effective >= 4) {
                worlds = live.reviewWorlds.worlds;
                metrics.shared = true;
            }
            worlds ??= sampledWorlds(context.policy.pool, view, seed);
            metrics.worldMs = performance.now() - started;
            if (profile.robust && phase === 'middle' && usage.middle === 1 && priority.score < 4 &&
                !priority.uncertain && disagreement(view, worlds) < 0.25) return selected;
            usage[phase]++;
            const sample = pairedSearch(runners, config.net, view, worlds, seed, check, metrics)(predictor);
            const tactical = await rankPairs(view, pool.native, scorer);
            const position = { view, record: observed, commands: pool.commands };
            const result = await choose(position, sample, profile, allowance, tactical, worlds);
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
            if (record.selective) Object.assign(record.selective, { ms: performance.now() - started, metrics });
        }
    };
}

module.exports = { choose, disagreement, attachInformedReview };
