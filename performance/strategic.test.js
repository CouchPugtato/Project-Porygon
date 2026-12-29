'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { solve, shortlist, eligibility } = require('./endgame_matrix');
const { schedule } = require('./strategic_positions');
const { diagnose, breakdown } = require('./strategic_report');
const { train, predict, examples } = require('./strategic_value');
const { broaden, StrategicLeaf, expand } = require('./strategic_search');
const { contributions } = require('./strategic_features');
const { eligible } = require('./strategic_fit');
const { workerCount } = require('./parallel_audit');

test('offline audits stay within the configured worker budget', () => {
    assert.equal(workerCount(undefined, 4), 2);
    assert.equal(workerCount(undefined, 32), 8);
    assert.equal(workerCount('6', 32), 6);
    for (const invalid of [0, -2, 1.5, 'many', 13]) assert.throws(() => workerCount(invalid, 32));
    assert.throws(() => workerCount(5, 8));
});

test('balanced game allocations never share a battle across splits', () => {
    const games = Array.from({ length: 1000 }, (_, index) => schedule(index));
    assert.equal(new Set(games.map(draw => draw.seed)).size, 1000);
    const groups = Object.groupBy(games, draw => draw.split);
    assert.deepEqual(Object.values(groups).map(group => group.length), [600, 200, 200]);
    for (const group of Object.values(groups)) {
        assert.equal(new Set(group.map(draw => draw.opponent)).size, 4);
        assert.equal(new Set(group.map(draw => draw.side)).size, 2);
    }
});

test('matrix solver preserves a shared decision across unknown teams', () => {
    const solution = solve([
        { weight: 0.5, payoffs: [[1], [0]] },
        { weight: 0.5, payoffs: [[0], [1]] }
    ]);
    assert.equal(solution.lower, 0.5);
    assert.deepEqual(solution.strategy, [0.5, 0.5]);
    const skewed = solve([{ weight: 9, payoffs: [[0], [1]] }, { weight: 1, payoffs: [[1], [0]] }]);
    assert.ok(skewed.lower > 0.89);
});

test('mixed replies punish exploitable pure actions', () => {
    const result = solve([{ weight: 1, payoffs: [[1, 0], [0, 1]] }]);
    assert.equal(result.lower, 0.5);
    assert.equal(result.incumbent, 0);
    assert.equal(result.exploitability, 0);
    assert.throws(() => solve([{ weight: 1, payoffs: [[0, 1], [1]] }]));
    assert.throws(() => solve([{ weight: 1, payoffs: [[NaN]] }]));
});

test('small legal lists retain every alternative once', () => {
    const moves = ['move 1 1', 'move 1 2', 'switch 3', 'move 2 1 terastallize'];
    assert.deepEqual(shortlist([...moves, moves[0]], 6), moves);
    assert.deepEqual(shortlist([...moves, 'move 3 1'], 4), moves.slice(0, 2).concat(moves[3], moves[2]));
});

test('late classification uses public faints and own living roster', () => {
    const view = { phase: 'move', side: 'p1', request: { active: [{}, {}],
        side: { pokemon: [{ condition: '1/2' }, { condition: '0 fnt' }] } }, log: ['|faint|p1a: A'] };
    assert.equal(eligibility(view).compact, false);
    view.log.push(...['A', 'B', 'C', 'D'].map(name => '|faint|p2a: ' + name));
    assert.equal(eligibility(view).compact, true);
    view.phase = 'switch';
    assert.equal(eligibility(view), null);
});

test('search adds missing kinds ahead of simulated actions', () => {
    const list = { pool: [{ command: 'old', kind: 'attack' }, { command: 'new', kind: 'attack' },
        { command: 'guard', kind: 'protect' }], commands: ['old', 'new'], native: ['old'] };
    assert.deepEqual(broaden('chosen', list, ['old'], 3), ['chosen', 'new', 'guard']);
});

test('an alternative must survive an independent deeper comparison', async () => {
    const view = { request: { side: { pokemon: Array(4).fill({ condition: '1/2' }) } }, log: [] };
    const worlds = Array.from({ length: 8 }, (_, index) => ({ index, weight: 0.125 }));
    const runner = { matched: async world => ({ scores: world.index < 4 ? [0, 1] : [1, 0] }) };
    const result = await expand([runner], worlds, view, ['a', 'b'], 123, Infinity, async () => {}, false);
    assert.equal(result.choice, 'a');
    assert.equal(result.branches, 16);
    assert.ok(result.confirmationGap < 0);
});

test('unavailable reconstruction contributes no artificial wins', () => {
    const row = { phase: 'middle', record: { detail: { played: 'a' } }, searches: [], shortlist: ['a'] };
    const reference = { pair: ['a', 'b'], screen: { ranking: [
        { command: 'a', value: 0.4 }, { command: 'b', value: 0.6 }] },
        gap: 0.1, confirmation: [{ gain: 0.25 }, { gain: -0.5 }] };
    const summary = breakdown([diagnose(row, reference), diagnose(row, { invalid: 'weak evidence' })]);
    assert.equal(summary.coverage, 0.5);
    assert.equal(summary.uncertainty.conflictingPanels, 1);
    assert.equal(summary.stages.generation.expectedGain.value, -0.125);
});

test('indispensable attacker is identified only when it survives to attack', () => {
    const attackers = [{ hp: 0.4 }, { hp: 1 }];
    const attacks = [[{ best: 1 }], [{ best: 0.25 }]];
    const counters = [[{ best: 0.5, first: 0.1 }, { best: 0.3, first: 0 }]];
    const evaluate = () => contributions(attacks, counters, attackers, [{ hp: 1 }]);
    assert.equal(evaluate()[0].unique, 1);
    counters[0][0].first = 0.5;
    assert.equal(evaluate()[0].unique, 0);
});

test('residual evaluator learns additional matchup information without changing the baseline', () => {
    const rows = [0, 1].map(outcome => ({ reference: { outcome, root: { score: 0.5, baseline: [1], extra: [outcome] } } }));
    const model = train(rows, 'matchup', 0.05);
    assert.equal(examples(rows).length, 2);
    assert.ok(predict(model, rows[1].reference.root) > 0.5);
    assert.ok(predict(model, rows[0].reference.root) < 0.5);
    assert.equal(predict(null, rows[0].reference.root), 0.5);
    assert.throws(() => predict(model, { baseline: [], extra: [] }));
    assert.equal(eligible({ leaf: { value: -1 }, pair: { value: 0.01 }, root: { value: 0 } }), false);
    const evaluator = new StrategicLeaf({}, model);
    assert.equal(evaluator.cache.size, 0);
});
