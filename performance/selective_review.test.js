'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { spawnSync } = require('node:child_process');
const { shortlist, budget, outcome, simulation, review, leafScores, sampledWorlds, rankPairs } = require('./selective_review');

test('review keeps the original action and distinct legal alternatives within budget', () => {
    const original = '/choose move 1 1, move 2';
    const pool = [original, 'move 1 1, move 2', 'switch 3, move 1', 'move 2, move 2'];
    const tactical = pool.slice(2).map(command => ({ command, kind: 'attack' }));
    assert.deepEqual(shortlist(original, pool, tactical, 3), [original, ...pool.slice(2)]);
    const allowance = budget(30);
    assert.equal(allowance.spend(20), true);
    assert.equal(allowance.spend(11), false);
    assert.equal(allowance.spend(-1), false);
    assert.equal(allowance.remaining, 10);
});

test('risk thresholds distinguish an exposed lead from a comeback', () => {
    assert.throws(() => outcome([], true), /invalid paired/);
    const rows = (first, second) => [first, second].map(scores => ({ scores, weight: 1 }));
    const lead = rows([0.7, 0.76], [0.7, 0.76]);
    assert.equal(outcome(lead, false, 1).change, true);
    assert.equal(outcome(lead, true, 1).change, false);
    const comeback = rows([0.01, 0.62], [0.55, 0.01]);
    assert.equal(outcome(comeback, true).change, true);
    assert.equal(outcome(comeback, false).change, false);
    assert.equal(outcome(rows([0.1, 0], [0.3, 0.3]), true).change, false);
});

test('simulations reuse identical branches and preserve terminal scores across blends', async () => {
    let count = 0;
    const runner = { async branch(world, side, command) {
        count++;
        if (command === 'win') return { reply: 'same', score: 1 };
        const prediction = await this.leaf.evaluate({});
        return { reply: 'same', score: prediction.score };
    } };
    const leaf = { evaluate: async () => ({ learned: 0.75, original: 0.25 }) };
    const sample = simulation(runner, leaf, { side: 'p1' }, [{ weight: 1 }], 17, async () => {});
    for (const blend of [0, 0.5, 1]) {
        const rows = await sample(['win', 'wait'], 0, 1, 2, blend);
        assert.deepEqual(rows[0].scores, [1, 0.25 + blend / 2]);
    }
    assert.equal(count, 2);
});

const integration = { skip: process.env.PORYGON_EXPERT_TESTS !== '1' };

test('one scorer handles successive requests and rejects work after shutdown', integration, async () => {
    const scorer = require('./tactical_pairs').tacticalScorer();
    const pair = Array(24).fill(0);
    try {
        const large = await scorer.score([512, 1, 1, ...Array(512).fill(pair).flat()].join(' '), 512);
        assert.equal(large.length, 512);
        assert.equal(large[511], '0 0 0');
        pair[0] = 1;
        const small = await scorer.score([1, 1, 1, ...pair].join(' '), 1);
        assert.match(small[0], / 1 0$/);
    } finally {
        await scorer.close();
    }
    await assert.rejects(scorer.score('', 1), /unavailable/);
});

test('native ranking recognizes joint knockouts and penalizes friendly damage', integration, () => {
    const action = (left, right, friendly = 0) => [left, right, 0, 0, 0, 0, friendly, 0, 0, 0, 0, 0];
    const pairs = [[action(0.6, 0), action(0.5, 0)], [action(1, 0), action(0, 1)],
        [action(1, 0, 0.3), action(0, 1)]];
    const result = spawnSync('build-local/throughput/tactical_pairs.exe', [], {
        input: [pairs.length, 1, 1, ...pairs.flat(2)].join(' '), encoding: 'utf8', windowsHide: true
    });
    assert.equal(result.status, 0);
    const rows = result.stdout.trim().split(/\r?\n/).map(line => line.split(' ').map(Number));
    assert.deepEqual(rows[0].slice(1), [1, 1]);
    assert.deepEqual(rows[1].slice(1), [2, 0]);
    assert.ok(rows[1][0] > rows[2][0]);
});

test('serial and parallel search agree on legal commands with native inference', integration, async () => {
    const { load } = require('./champions');
    const { Branches } = require('./live_search');
    const { assignment, collect } = require('./expert_positions');
    const context = await load();
    const check = async () => {};
    const draw = assignment(9, 1580000000);
    const { position } = await collect(context, draw, check);
    const { view, played, commands } = position;
    const worlds = sampledWorlds(context.policy.pool, view, 1744000000);
    const parent = context.ctx.parents[draw.lane];
    const workers = [];
    try {
        for (let index = 0; index < 2; index++) workers.push({
            runner: new Branches(parent, context.ctx.data), leaf: await leafScores(context.ctx.config.net, parent)
        });
        const options = commands.slice(0, 4);
        const ranked = await rankPairs(view, options);
        assert.ok(ranked.every(row => options.includes(row.command)));
        const run = partner => simulation(workers[0].runner, workers[0].leaf, view, worlds, 1777, check, partner);
        const serial = await run()(options, 0, 4, 2, 0.5);
        const parallel = run(workers[1]);
        assert.deepEqual(await parallel(options, 0, 4, 2, 0.5), serial);
        const result = await review({ view, commands: options, record: { detail: { played } } }, parallel,
            { blend: 0.5, adaptive: true, tactical: true, risk: true }, budget(24), ranked);
        assert.ok(options.includes(result.choice));
        assert.ok(result.branches <= 24);
        assert.ok(result.turnLimit <= 80);
        const leading = async (actions, offset, count) => Array.from({ length: count }, () => ({
            weight: 1, scores: actions.map((_, index) => index === 1 ? 0.9 : 0.1)
        }));
        const alternate = await review({ view, commands: options, record: { detail: { played } } }, leading,
            { adaptive: true }, budget(), ranked);
        assert.equal(alternate.choice, options[1]);
        assert.ok(alternate.turnLimit <= 80);
    } finally {
        await Promise.all(workers.flatMap(worker => [worker.runner.close(), worker.leaf.close()]));
    }
});

