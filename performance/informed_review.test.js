'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { speedEvidence, speedLikelihood, statsFor } = require('./speed_evidence');
const { TeamHistory, normalize, informedWorlds } = require('./empirical_beliefs');
const { pairedSearch } = require('./paired_search');
const { initialTeams, rosterId, trajectory } = require('./observation_data');
const { predictionErrors, summarizeErrors } = require('./hidden_accuracy');

function moves(events = [], attack = 'Tackle') {
    const log = ['|switch|p1a: Ally|Pikachu, L80|100/100', '|switch|p2a: Enemy|Raichu, L80|100/100',
        ...events, '|turn|2', '|move|p2a: Enemy|' + attack + '|p1a: Ally', '|move|p1a: Ally|Tackle|p2a: Enemy'];
    const pokemon = [{ ident: 'p1: Ally', stats: { spe: 200 } }];
    return speedEvidence({ log, side: 'p1', request: { side: { pokemon } } });
}

test('order evidence respects priority rooms boosts and speed ties', () => {
    assert.equal(moves([], 'Quick Attack').length, 0);
    assert.equal(moves(['|-fieldstart|move: Trick Room'])[0].faster, false);
    assert.equal(moves(['|-sidestart|p2: Rival|move: Tailwind'])[0].threshold, 100);
    assert.equal(moves(['|-boost|p2a: Enemy|spe|2'])[0].threshold, 100);
    assert.equal(moves(['|-status|p2a: Enemy|par'])[0].threshold, 400);
    const set = { species: 'Pikachu', level: 80, ability: 'Static', nature: 'Serious' };
    const sets = [{ key: 'p2: Enemy', set }];
    const evidence = moves();
    assert.ok(speedLikelihood(sets, evidence) < 1);
    assert.equal(speedLikelihood(sets, [{ ...evidence[0], threshold: statsFor(set).spe }]), 1);
    const worlds = [{ sets, weight: 0.5 }, { sets: [{ key: sets[0].key, set: { ...set, item: 'Choice Scarf' } }], weight: 0.5 }];
    assert.ok(normalize(worlds, evidence) > 1);
    assert.ok(worlds[1].weight > worlds[0].weight);
    assert.ok(Math.abs(worlds[0].weight + worlds[1].weight - 1) < 1e-10);
});

test('branch reuse preserves terminal scores and restores the live runner after failure', async () => {
    const leaf = {};
    const runner = { horizon: 12, leaf, extend: true, response: 'raw',
        async branch(position, side, command) {
            if (command === 'bad') throw Error('failed branch');
            return { reply: 'same', score: 1 };
        } };
    const stats = {};
    const sample = pairedSearch([runner], null, { side: 'p1' }, [{ weight: 1 }], 500, async () => {}, stats)(null);
    for (const blend of [0, 0.5, 1]) assert.equal((await sample(['win'], 0, 1, 2, blend))[0].scores[0], 1);
    assert.equal(stats.branches, 1);
    await assert.rejects(sample(['bad'], 0, 1, 2, 0), /failed branch/);
    assert.equal(runner.leaf, leaf);
    assert.equal(runner.horizon, 12);
    assert.equal(runner.extend, true);
    assert.equal(runner.response, 'raw');
});

test('outcome trajectories omit forced switches and repeated turn requests', () => {
    const move = turn => ({ phase: 'middle', view: { turn }, record: { detail: { played: 'attack' } },
        message: { options: [{ command: 'attack', action: 1, action2: 3 }] } });
    const positions = trajectory([move(1), move(2), move(2), { phase: 'switch' }, move(3)], 2);
    assert.deepEqual(positions.map(position => position.view.turn), [1, 3]);
    assert.equal(positions[0].action2, 17);
});

const integration = { skip: process.env.PORYGON_EXPERT_TESTS !== '1' };

test('observational prior and batched inference preserve public state and legal scores', integration, async () => {
    const { load } = require('./champions');
    const { assignment, collect } = require('./expert_positions');
    const { evaluator } = require('./expert_value');
    const { simulation, leafScores } = require('./selective_review');
    const { Branches } = require('./live_search');
    const context = await load();
    const check = async () => {};
    const draw = assignment(9, 1580000000);
    const { position } = await collect(context, draw, check);
    const { view, commands } = position;
    const history = new TeamHistory(context.policy.pool);
    for (const team of initialTeams(1912300000, 0)) history.add(team);
    const saved = structuredClone(view);
    const { worlds } = informedWorlds(history, view, 1744000000);
    assert.deepEqual(view, saved);
    const truth = initialTeams(draw.seed, draw.side);
    assert.equal(rosterId(truth[draw.side]), rosterId(view.request.side.pokemon));
    const report = summarizeErrors(predictionErrors(view, worlds, truth[1 - draw.side]));
    assert.ok(report.moves.count > 0 && report.moves.coverage <= 1);
    const parent = context.ctx.parents[draw.lane];
    const runners = [new Branches(parent, context.ctx.data), new Branches(parent, context.ctx.data)];
    const predictor = await evaluator(parent, 2);
    const network = context.ctx.config.net;
    const leaf = await leafScores(network, parent);
    try {
        const choices = commands.slice(0, 3);
        const original = simulation(runners[0], leaf, view, worlds, 777, check);
        const stats = {};
        const batched = pairedSearch(runners, network, view, worlds, 777, check, stats)(predictor);
        assert.deepEqual(await batched(choices, 0, 4, 2, 0.5), await original(choices, 0, 4, 2, 0.5));
        assert.equal(stats.batches, 1);
        assert.ok(stats.leaves > 1);
    } finally {
        await Promise.all([...runners, predictor, leaf].map(service => service.close()));
    }
});

test('native outcome fit rejects missing splits and restores the best validation epoch', integration, async () => {
    const fs = require('node:fs/promises');
    const path = require('node:path');
    const { tmpdir } = require('node:os');
    const { spawnSync } = require('node:child_process');
    const { encodeView } = require('./expert_value');
    const { assignment, collect } = require('./expert_positions');
    const context = await require('./champions').load();
    const parent = context.ctx.parents[0];
    const directory = await fs.mkdtemp(path.join(tmpdir(), 'outcome-'));
    const views = path.join(directory, 'views');
    const labels = path.join(directory, 'labels');
    const checkpoint = path.join(directory, 'student.bin');
    const executable = process.env.PORYGON_EXPERT_FIT ?? 'build-local/throughput/expert_fit.exe';
    const fit = () => spawnSync(executable, [parent.checkpoint, parent.contract, views, labels, checkpoint,
        'b'.repeat(64), 'outcome', '7289', '2'], { encoding: 'utf8', windowsHide: true, env: { ...process.env, OMP_NUM_THREADS: '1' } });
    try {
        const games = [];
        for (let index = 0; index < 3; index++) {
            const draw = assignment(index, 1570000000);
            games.push(await collect(context, draw, async () => {}, moves => trajectory(moves, 3)));
        }
        const rows = games.flatMap((game, split) => game.position.map(({ view }) => ({ view, split, outcome: game.outcome })));
        await fs.writeFile(views, rows.map(row => encodeView(row.view)).join(''));
        const encode = label => [rows.length, ...rows.map((row, index) => [index, label(row), row.outcome].join(' '))].join('\n');
        await fs.writeFile(labels, encode(() => 0));
        assert.match(fit().stderr, /invalid outcome data/);
        await fs.writeFile(labels, encode(row => row.split));
        const result = fit();
        assert.equal(result.status, 0, result.stderr);
        const report = result.stdout.trim().split(/\r?\n/).map(line => JSON.parse(line));
        const best = report.filter(row => row.split === 'validation').sort((left, right) => left.brier - right.brier)[0];
        assert.equal(report.at(-1).epoch, best.epoch);
        assert.equal(report.at(-1).count, games[2].position.length);
        assert.ok(report.every(row => Number.isFinite(row.brier)));
    } finally {
        await fs.rm(directory, { recursive: true, force: true });
    }
});
