'use strict';

const { inferenceSeed } = require('../tools/counterfactual_rollout');
const { describe } = require('./expert_positions');
const { fromView } = require('./strategy_features');
const { endgame } = require('./reply_mix');
const { InvalidBranch } = require('./rollout_pair');
const { InformationTree } = require('./information_tree');
const { searchSession } = require('./search_budget');

const balancedSearch = Object.freeze({
    stages: Object.freeze([Object.freeze({ width: 8, worlds: 8, depth: 2, responses: 1, continuations: 1 })]),
    branches: 64,
    turns: 128
});

function attachSearch(agent, context, lane, plan = balancedSearch, quotas = { opening: 1, middle: 2, late: 1 }) {
    const { config } = agent;
    const originalReview = config.review;
    const tree = plan.tree ? new InformationTree() : null;
    const history = plan.persistent ? new Map() : null;
    let remaining, records;
    if (!config.fixedWork || !originalReview) throw Error('offline search requires a fixed work champion');
    config.review = async (runners, view, options, live, deadline, record, original) => {
        if (!remaining || records !== agent.records) {
            records = agent.records;
            remaining = { ...quotas };
            history?.clear();
            tree?.reset();
        }
        const selected = await originalReview(runners, view, options, live, deadline, record, original);
        const played = options.commands[selected];
        const message = live.actionMessage;
        if (view.phase !== 'move' || !played || !message?.options?.length) return selected;
        const phase = endgame(view) ? 'late' : view.turn <= 3 ? 'opening' : 'middle';
        if (!remaining[phase]) return selected;
        const detail = { played, raw: message.command, teacher: record.tactical ?? played };
        const position = describe(context, lane, view, { ...record, detail }, message, phase);
        if (!position) return selected;
        const features = fromView(view);
        position.critical = phase === 'late' || Math.max(features[11], features[21]) >= 2;
        const seed = inferenceSeed(live.seed, record.index, 310);
        const started = performance.now();
        remaining[phase]--;
        try {
            const search = searchSession(runners, context.policy.pool, view, seed, live.check, history);
            let allocation = plan;
            if (plan.propose) {
                const proposed = await plan.propose(position, message.options);
                const legal = new Set(message.options.map(option => option.command));
                if (proposed.commands[0] !== played || proposed.commands.some(command => !legal.has(command)))
                    throw Error('candidate outside legal action pool');
                position.commands = proposed.commands;
                allocation = proposed.plan;
            }
            const result = await search(position, allocation, tree);
            if (!position.commands.includes(result.choice)) throw Error('illegal expert choice');
            record.search = { ...result, phase, changed: result.choice !== played };
            if (!options.commands.includes(result.choice)) options.commands.push(result.choice);
            return options.commands.indexOf(result.choice);
        } catch (error) {
            if (!(error instanceof InvalidBranch)) throw error;
            record.search = { phase, invalid: error.message };
            return selected;
        } finally {
            if (record.search) record.search.ms = performance.now() - started;
        }
    };
}

module.exports = { attachSearch, balancedSearch };
