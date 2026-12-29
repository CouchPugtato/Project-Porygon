'use strict';

const { inferenceSeed } = require('../tools/counterfactual_rollout');
const { digest } = require('../tools/entity_trial');
const { reply } = require('./reply_mix');
const { fromView } = require('./strategy_features');
const { value } = require('./strategy_value');
const { InvalidBranch } = require('./rollout_pair');

function pairedSearch(runners, network, view, worlds, seed, check, metrics = {}) {
    const branches = new Map();
    const leaves = new Map();
    Object.assign(metrics, { branches: 0, leaves: 0, hits: 0, batches: 0, inferenceMs: 0, simulationMs: 0 });

    function observe(observation) {
        const key = digest([observation.side, observation.log, observation.request]);
        if (leaves.has(key)) {
            metrics.hits++;
            return leaves.get(key);
        }
        const original = value(network, { x: fromView(observation) });
        if (!Number.isFinite(original)) throw Error('invalid position score');
        const leaf = { observation, original, scores: new Map() };
        leaves.set(key, leaf);
        return leaf;
    }

    async function branch(runner, index, command, depth) {
        const key = [index, depth, command].join(':');
        if (branches.has(key)) return branches.get(key);
        await check();
        const rolloutSeed = inferenceSeed(seed, index, 220);
        const { response, horizon, extend, leaf } = runner;
        let evaluation;
        try {
            runner.response = reply(index, rolloutSeed);
            runner.horizon = depth;
            runner.extend = false;
            runner.leaf = { evaluate(observation) {
                evaluation = observe(observation);
                return { score: evaluation.original };
            } };
            metrics.branches++;
            const result = await runner.branch(worlds[index].position, view.side, command, rolloutSeed);
            const saved = { reply: result.reply, score: result.score, evaluation };
            branches.set(key, saved);
            return saved;
        } finally {
            Object.assign(runner, { response, horizon, extend, leaf });
        }
    }

    return function sampler(predictor) {
        return async (commands, offset, count, depth, blend) => {
            if (!runners.length || !commands.length || count < 1 || offset < 0 || offset + count > worlds.length)
                throw Error('invalid paired search batch');
            const start = performance.now();
            const rows = Array.from({ length: count }, (_, index) => ({ weight: worlds[offset + index].weight, results: [] }));
            const pending = new Set();
            const jobs = rows.flatMap((row, index) => commands.map((command, slot) => ({ row, index, command, slot })));
            for (let first = 0; first < jobs.length; first += runners.length) {
                const results = await Promise.allSettled(jobs.slice(first, first + runners.length).map(async (job, lane) => {
                    const result = await branch(runners[lane], offset + job.index, job.command, depth);
                    job.row.results[job.slot] = result;
                    if (blend && result.evaluation && !result.evaluation.scores.has(predictor)) pending.add(result.evaluation);
                }));
                const failures = results.filter(result => result.status === 'rejected');
                if (failures.length) throw (failures.find(result => !(result.reason instanceof InvalidBranch)) ?? failures[0]).reason;
            }
            const inferenceStart = performance.now();
            metrics.simulationMs += inferenceStart - start;
            const evaluations = [...pending];
            for (let first = 0; first < evaluations.length; first += 32) {
                await check();
                const batch = evaluations.slice(first, first + 32);
                const values = await predictor.predict(batch.map(entry => entry.observation));
                batch.forEach((entry, index) => entry.scores.set(predictor, values[index]));
                metrics.leaves += batch.length;
                metrics.batches++;
            }
            metrics.inferenceMs += performance.now() - inferenceStart;
            return rows.map(({ weight, results }) => {
                if (results.some(result => result.reply !== results[0].reply)) throw Error('opponent saw candidate action');
                const scores = results.map(({ score, evaluation }) => blend && evaluation
                    ? score + blend * (evaluation.scores.get(predictor) - score) : score);
                return { weight, scores };
            });
        };
    };
}

module.exports = { pairedSearch };
