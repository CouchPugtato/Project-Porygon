'use strict';

const { parentPort, workerData } = require('node:worker_threads');
const { on } = require('node:events');
const { setTimeout: delay } = require('node:timers/promises');
const { load } = require('./champions');
const { compare, gap } = require('./expert');
const { assignment, collect, describe } = require('./expert_positions');
const { splitFor, teacherTarget } = require('./expert_examples');
const { Branches } = require('./live_search');
const { WeightedWorlds } = require('./weighted_worlds');
const { InvalidBranch } = require('./rollout_pair');
const { reply } = require('./reply_mix');
const { inferenceSeed, seedTuple } = require('../tools/counterfactual_rollout');
const { digest } = require('../tools/entity_trial');

function select(moves, seed) {
    const selected = [];
    for (const [phase, fraction] of [['opening', 1], ['middle', 1.5], ['late', 1], ['switch', 0.4]]) {
        const available = moves.filter(move => move.phase === phase);
        const stream = inferenceSeed(seed, selected.length, 71);
        const count = Math.floor(fraction + (stream % 100) / 100);
        for (let index = 0; index < count && available.length; index++) {
            const chosen = inferenceSeed(stream, index, 72) % available.length;
            selected.push(available.splice(chosen, 1)[0]);
        }
    }
    return selected;
}

async function verifyPair(context, position, alternative, seed, check) {
    const { view, lane, played } = position;
    const beliefs = new WeightedWorlds(context.policy.pool, seedTuple(seed, 0, 68));
    const stats = beliefs.update(view, Infinity);
    if (beliefs.worlds.length !== 8 || stats.effective < 4) throw new InvalidBranch('weak verification');
    const runner = new Branches(context.ctx.parents[lane], context.ctx.data);
    const rows = [];
    try {
        for (const [index, world] of beliefs.worlds.entries()) {
            await check();
            const rolloutSeed = inferenceSeed(seed, index, 69);
            runner.response = reply(index, rolloutSeed);
            const { scores } = await runner.matched(world, { view, commands: [played, alternative] },
                rolloutSeed, Boolean(index % 2));
            if (scores.some(score => ![0, 0.5, 1].includes(score))) throw Error('nonterminal continuation');
            rows.push({ weight: world.weight, scores });
        }
        const continuation = rows.reduce((total, row) => total + row.weight * row.scores[0], 0);
        return { gain: Math.max(-1, Math.min(1, gap(rows))), continuation: Math.min(1, continuation), rows };
    } finally {
        await runner.close();
    }
}

async function label(context, task, check) {
    const draw = assignment(task.index, task.seed);
    const game = await collect(context, draw, check, moves => select(moves, draw.seed).map(move =>
        describe(context, draw.lane, move.view, move.record, move.message, move.phase)).filter(Boolean));
    const rows = [], invalid = [];
    for (const [index, position] of game.position.entries()) {
        const seed = inferenceSeed(draw.seed, index, 72);
        const replacement = position.phase === 'switch';
        const audit = replacement ? {} : await compare(context, position, seed, check, task.budget);
        if (audit.invalid) {
            invalid.push(audit.invalid);
            continue;
        }
        const target = teacherTarget(position, audit, task.budget);
        try {
            const verification = replacement ? null :
                await verifyPair(context, position, target.alternative, inferenceSeed(draw.seed, index, 73), check);
            rows.push({ position, target, verification, split: splitFor(game.roster), roster: game.roster,
                outcome: game.outcome, review: audit.reviews?.[task.budget].difference ?? null,
                checks: audit.checks ?? [], seed });
        } catch (error) {
            if (!(error instanceof InvalidBranch)) throw error;
            invalid.push(error.message);
        }
    }
    return { draw, rows, invalid, fingerprint: digest([draw, rows, invalid]),
        decisions: Math.max(1, game.position.length), games: 1 };
}

async function worker() {
    const context = await load();
    async function check() {
        while (true) {
            const signal = Atomics.load(workerData.signal, 0);
            if (signal < 0 || Date.now() >= workerData.deadline) throw Error('collection interrupted');
            if (!signal) return;
            await delay(250);
        }
    }
    for await (const [task] of on(parentPort, 'message')) {
        if (!task) break;
        await check();
        parentPort.postMessage(await label(context, task, check));
    }
}

function selectRows(completed, count, excluded) {
    const rows = [], views = new Set(), duplicates = [], failures = {};
    const ordered = [...completed.values()].sort((left, right) => left.result.draw.seed - right.result.draw.seed);
    for (const { result } of ordered) {
        for (const reason of result.invalid) failures[reason] = (failures[reason] ?? 0) + 1;
        for (const row of result.rows) {
            const hash = digest(row.position.view);
            if (excluded.has(row.roster) || views.has(hash)) {
                duplicates.push(hash);
                continue;
            }
            views.add(hash);
            rows.push(row);
            if (rows.length === count) return { rows, duplicates, failures };
        }
    }
    throw Error('only ' + rows.length + ' eligible samples collected for ' + count);
}

if (require.main === module && workerData) worker().finally(() => parentPort.close()).catch(error => { throw error; });

module.exports = { select, selectRows, verifyPair, label };
