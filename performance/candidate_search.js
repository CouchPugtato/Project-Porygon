'use strict';

const { endgame } = require('./reply_mix');
const { reviewer } = require('./depth_review');
const { Field, decide } = require('./defense');
const { candidates } = require('./decision_audit');
const { expand } = require('./strategic_search');
const { shortlist } = require('./candidate_ranker');
const { InvalidBranch } = require('./rollout_pair');
const { inferenceSeed } = require('../tools/counterfactual_rollout');

function allocate(adaptive) {
    let middle = 0, late = 0, remaining = 17;
    function available(turn, ending) {
        if (ending) return late < (adaptive ? 2 : 1) && remaining >= 3;
        return turn >= 4 && middle < (adaptive ? 3 : 2) && remaining >= (late ? 3 : 8);
    }
    function width(turn, ending, record, proposals) {
        if (!available(turn, ending)) return 0;
        if (!adaptive) return ending ? 5 : 6;
        const [first, second] = proposals.pool;
        const close = second && first.score - second.score < 0.05;
        const uncertain = record.estimate?.error > 0.04 || record.agreement === false || close;
        const budget = remaining - (ending || late ? 0 : 5);
        return Math.min(budget, uncertain ? (ending ? 5 : 6) : 3);
    }
    function spend(ending, count) {
        if (ending) late++;
        else middle++;
        remaining -= count;
    }
    return { available, width, spend };
}

function beginCandidate(context, config, model, adaptive) {
    const { policy, ctx } = context;
    const review = reviewer(policy.pool, policy.settings);
    const budget = allocate(adaptive);
    config.endgame = view => endgame(view) || budget.available(view.turn, false);
    config.review = async (runners, view, options, live, deadline, record, original) => {
        const ending = endgame(view);
        const incumbent = record.eligible || ending
            ? await review(runners, view, options, live, deadline, record, original) : original;
        if (record.review || view.phase !== 'move' || !budget.available(view.turn, ending) ||
            deadline - performance.now() < 600 || live.reviewWorlds?.view !== view ||
            live.reviewWorlds.worlds.length !== 8 || record.update.effective < 4) return incumbent;
        const played = options.commands[incumbent];
        const message = live.actionMessage;
        const board = new Field();
        for (const line of view.log) if (line) board.event(line);
        const defense = decide(board, view.request, message, ctx.data, 'defense');
        const teacher = defense?.index >= 0 ? message.options[defense.index].command : message.command;
        const detail = { raw: message.command, teacher, played };
        const proposals = candidates(view, { ...record, detail }, message, ctx);
        const width = budget.width(view.turn, ending, record, proposals);
        const commands = shortlist(model, view, proposals, played, record.simulated ?? [], width);
        if (commands.length < 2) return incumbent;
        budget.spend(ending, commands.length);
        const started = performance.now();
        const seed = inferenceSeed(live.seed, record.index, 88);
        record.cacheHits ??= 0;
        for (const runner of runners) runner.record = record;
        const evidence = record.review = { played, late: ending, strategic: true, width, branches: 0 };
        try {
            const result = await expand(runners, live.reviewWorlds.worlds, view, commands, seed,
                Math.min(deadline, started + 1250), live.check, false);
            Object.assign(evidence, result);
            evidence.reason = result.choice === played ? 'incumbent preferred' : 'changed';
            if (result.choice === played) return incumbent;
            if (!options.commands.includes(result.choice)) options.commands.push(result.choice);
            return options.commands.indexOf(result.choice);
        } catch (error) {
            if (!(error instanceof InvalidBranch)) throw error;
            evidence.reason = error.message;
            return incumbent;
        } finally {
            evidence.elapsedMs = performance.now() - started;
        }
    };
}

module.exports = { allocate, beginCandidate };
