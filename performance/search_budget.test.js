'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { InformationTree, observationKey } = require('./information_tree');
const { limits, compare, scenarios, survivors, searchSession } = require('./search_budget');
const { balancedSearch, attachSearch } = require('./experimental_search');

const settings = { width: 4, worlds: 4, responses: 2, continuations: 2, depth: 2, turns: 128, branches: 64 };
const view = { side: 'p1', turn: 2, log: ['|turn|2'], request: { active: [] } };
const message = { command: '/choose move 1', options: [{ command: '/choose move 1' }, { command: '/choose move 2' }] };

test('balanced search stays opt in and cannot run on the timed champion', () => {
    const [stage] = balancedSearch.stages;
    const count = scenarios(stage).length * stage.width;
    assert.equal(count, balancedSearch.branches);
    assert.equal(count * stage.depth, balancedSearch.turns);
    assert.throws(() => attachSearch({ config: {} }, {}, 0), /fixed work/);
});

test('budget separates world response and continuation samples and rejects overspending', async () => {
    const draws = scenarios(limits(settings));
    assert.equal(draws.length, 16);
    assert.equal(new Set(draws.map(draw => JSON.stringify(draw))).size, 16);
    assert.equal(new Set(draws.map(draw => draw.world)).size, 4);
    for (const invalid of [{ width: 1 }, { depth: -1 }, { worlds: Infinity }, { responses: 5 }, { continuations: 0 }])
        assert.throws(() => limits({ ...settings, ...invalid }));
    const search = searchSession([{}], null, view, 22, async () => {});
    const position = { view, commands: ['move 1', 'move 2'] };
    await assert.rejects(search(position, { stages: [settings], branches: 31, turns: 128 }), /exceeds budget/);
    await assert.rejects(search(position, { stages: [settings], branches: 64, turns: 63 }), /exceeds budget/);
});

test('paired ranking preserves the incumbent and a competitive uncertain alternative', () => {
    const commands = ['original', 'leader', 'safe', 'uncertain'];
    const ranking = compare([0, 1, 0, 1].map(score => ({ weight: 1, scores: [0.3, 0.8, 0.6, score] })), commands);
    assert.deepEqual(survivors(ranking, 'original', 3), ['original', 'leader', 'uncertain']);
    assert.ok(Math.abs(ranking[0].gain - 0.5) < 1e-8);
    assert.throws(() => compare([{ weight: 0, scores: [0] }], ['one']));
});

test('tree groups indistinguishable observations and prunes incompatible histories', () => {
    const tree = new InformationTree();
    const first = tree.simulation();
    assert.equal(first.select(view, message, 0), 0);
    const equivalent = { ...view, hidden: 'unknown' };
    assert.equal(observationKey(view), observationKey(equivalent));
    assert.equal(tree.simulation().select(equivalent, message, 1), 0);
    first.backup(0.2);
    const next = tree.simulation();
    assert.equal(next.select(equivalent, message, 0), 1);
    next.backup(0.9);
    assert.equal(tree.nodes.size, 1);
    assert.equal(tree.advance(view)[0], message.options[1].command);
    tree.reset();
    assert.equal(tree.hits, 0);
    assert.equal(tree.nodes.size, 0);
    tree.simulation().select(view, message, 0);
    assert.deepEqual(tree.advance({ ...view, request: { active: [{}] } }), []);
    assert.equal(tree.nodes.size, 0);
    tree.simulation().select(view, message, 0);
    tree.advance({ ...view, log: ['|switch|p2a: unexpected'] });
    assert.equal(tree.nodes.size, 0);
});

test('tree rollout matches fixed continuation before exploring alternatives', {
    skip: process.env.PORYGON_EXPERT_TESTS !== '1'
}, async () => {
    const { load } = require('./champions');
    const { collect, assignment } = require('./expert_positions');
    const { Branches } = require('./live_search');
    const { Leaf } = require('./strategy_leaf');
    const { treeBranch } = require('./tree_branch');
    const { sampledWorlds } = require('./selective_review');
    const context = await load();
    const draw = assignment(9, 1580000000);
    const { position } = await collect(context, draw, async () => {});
    const worlds = sampledWorlds(context.policy.pool, position.view, 1744000000);
    const parent = context.ctx.parents[draw.lane];
    const runner = new Branches(parent, context.ctx.data);
    runner.leaf = new Leaf(parent, context.ctx.config.net);
    runner.horizon = 3;
    runner.record = { cacheHits: 0 };
    try {
        const args = [worlds[0].position, position.view.side, position.played, 777];
        const expected = await runner.branch(...args);
        const actual = await treeBranch(runner, ...args, new InformationTree().simulation());
        assert.equal(actual.score, expected.score);
        assert.equal(actual.reply, expected.reply);
    } finally {
        await runner.close();
        await runner.leaf.close();
    }
});
