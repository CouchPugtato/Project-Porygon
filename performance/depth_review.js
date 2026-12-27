'use strict';

const { inferenceSeed, seedTuple } = require('../tools/counterfactual_rollout');
const { responses } = require('./strategy_leaf');
const { WeightedWorlds } = require('./weighted_worlds');
const { InvalidBranch } = require('./rollout_pair');
const { order } = require('./decision_audit');
const { canonical } = require('./expanded_actions');
const { reply, diverse, endgame } = require('./reply_mix');

function selection(options, record, originalCommand, limit) {
    const commands = new Map();
    const includeCommand = (command) => {
        if (command && !commands.has(canonical(command))) commands.set(canonical(command), command);
    };
    includeCommand(originalCommand);
    for (const command of record.simulated ?? []) includeCommand(command);
    for (const command of options.commands.slice(0, 5)) includeCommand(command);
    for (const command of options.proposal?.screened ?? []) includeCommand(command);
    return [...commands.values()].slice(0, limit);
}

function accept(screenRanking, confirmationRanking, originalCommand) {
    if (screenRanking[0].command === originalCommand || screenRanking[0].command !== confirmationRanking[0].command)
        return originalCommand;
    const reference = confirmationRanking.find((candidate) => candidate.command === originalCommand);
    if (!reference || confirmationRanking[0].value - reference.value < 0.05) return originalCommand;
    return confirmationRanking[0].command;
}

function finalistsFor(screenRanking, originalCommand, settings) {
    const baseline = screenRanking.find((candidate) => candidate.command === originalCommand);
    if (
        !baseline ||
        screenRanking[0].command === originalCommand ||
        screenRanking[0].value - baseline.value < (settings.margin ?? 0)
    )
        return [];
    return [
        originalCommand,
        ...screenRanking
            .filter((candidate) => candidate.command !== originalCommand)
            .slice(0, settings.finalists ?? 3)
            .map((candidate) => candidate.command),
    ];
}

function reviewer(pool, settings) {
    let regularReviews = 0,
        lateReviews = 0;
    const priority = settings.budget ? require('./priority_search') : null;
    const allocate = priority?.allocate(settings.budget);
    return async function review(runners, view, options, config, deadline, record, original) {
        if (
            view.phase !== 'move' ||
            record.worlds < 4 ||
            record.update.effective < 3 ||
            deadline - performance.now() < 500
        )
            return original;
        const isEndgame = settings.endgame && endgame(view);
        if (isEndgame ? lateReviews >= settings.endgame : regularReviews >= settings.limit) return original;
        const originalCommand = options.commands[original];
        let plan;
        if (priority) {
            if (record.update.effective < 4 || options.commands.length < 2) return original;
            plan = allocate(view.turn, isEndgame, priority.signals(view, record, options, originalCommand));
            if (!plan) return original;
        }
        let actions = plan
            ? priority.priorityActions(view, options, originalCommand, plan.width)
            : settings.diverse
              ? diverse(view, options, originalCommand, isEndgame ? 4 : settings.width)
              : selection(options, record, originalCommand, settings.width);
        if (settings.student) {
            actions = require('./search_student').shortlist(settings.student, view, actions);
            if (!actions) return original;
        }
        if (actions.length < 2) return original;
        const evidence = (record.review = {
            played: originalCommand,
            candidates: actions.length,
            reason: 'pending',
            branches: 0,
        });
        if (plan) evidence.plan = plan;
        const started = performance.now();
        if (settings.ms) deadline = Math.min(deadline, started + settings.ms);
        if (isEndgame) {
            lateReviews++;
            evidence.late = true;
        } else regularReviews++;
        const seed = inferenceSeed(config.seed, record.index, 71);
        async function batch(commands, passIndex) {
            const reused = passIndex === 0 && settings.reuse && config.reviewWorlds?.view === view;
            const beliefs = reused ? config.reviewWorlds : new WeightedWorlds(pool, seedTuple(seed, passIndex, 8));
            const stats = reused
                ? record.update
                : beliefs.update(view, Math.min(performance.now() + config.rebuildMs, deadline));
            if (reused) evidence.reused = true;
            if (beliefs.worlds.length < settings.samples || stats.effective < 4)
                throw new InvalidBranch('weak evidence');
            const forecast = settings.opponent
                ? require('./opponent_review').panel(view, beliefs.worlds, settings, evidence)
                : null;
            const rows = [];
            let samples = settings.samples;
            for (let batchStart = 0; batchStart < samples; batchStart += runners.length) {
                await config.check();
                if (performance.now() >= deadline) throw new InvalidBranch('review deadline');
                const jobs = runners.slice(0, samples - batchStart).map(async (runner, runnerIndex) => {
                    const worldIndex = batchStart + runnerIndex;
                    const world = beliefs.worlds[worldIndex];
                    runner.horizon = passIndex ? (plan?.depth ?? (isEndgame ? 6 : 4)) : 2;
                    runner.extend = false;
                    runner.record = record;
                    const rolloutSeed = inferenceSeed(seed, passIndex * 8 + worldIndex, 9);
                    const replyIndex = worldIndex + passIndex;
                    if (forecast) runner.response = forecast.response(replyIndex, rolloutSeed);
                    else if (settings.mix) runner.response = reply(replyIndex, rolloutSeed);
                    else runner.response = responses(replyIndex);
                    const result = await runner.matched(world, { view, commands }, rolloutSeed, !!(worldIndex % 2));
                    return { weight: forecast?.mass[worldIndex] ?? world.weight, scores: result.scores };
                });
                const results = await Promise.allSettled(jobs);
                for (const result of results)
                    if (result.status === 'rejected' && !(result.reason instanceof InvalidBranch))
                        throw result.reason;
                for (const result of results) {
                    if (result.status === 'rejected') throw result.reason;
                    rows.push(result.value);
                    evidence.branches += commands.length;
                }
                if (passIndex && rows.length === settings.samples && (forecast || plan?.extra)) {
                    const extra = forecast ? forecast.extra(rows) : priority.unresolved(rows) ? plan.extra : 0;
                    samples = Math.min(beliefs.worlds.length, samples + extra);
                    evidence.extra = samples - settings.samples;
                }
            }
            if (performance.now() > deadline) throw new InvalidBranch('review deadline');
            return order(rows, commands);
        }
        try {
            record.cacheHits ??= 0;
            const screenRanking = await batch(actions, 0);
            evidence.screenMs = performance.now() - started;
            const finalists = finalistsFor(screenRanking, originalCommand, settings);
            if (finalists.length === 0) {
                evidence.reason = 'incumbent preferred';
                return original;
            }
            const confirmationRanking = await batch(finalists, 1);
            evidence.confirmMs = performance.now() - started - evidence.screenMs;
            const choice = accept(screenRanking, confirmationRanking, originalCommand);
            evidence.reason = choice === originalCommand ? 'unconfirmed' : 'changed';
            if (choice === originalCommand) return original;
            if (!options.commands.includes(choice)) options.commands.push(choice);
            return options.commands.indexOf(choice);
        } catch (error) {
            if (!(error instanceof InvalidBranch)) throw error;
            evidence.reason = error.message;
            return original;
        } finally {
            evidence.elapsedMs = performance.now() - started;
        }
    };
}

module.exports = { reviewer, selection, accept, finalistsFor };
