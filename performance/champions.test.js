'use strict';

const assert = require('node:assert/strict');
const test = require('node:test');
const { verified } = require('./native');
const { current, load, reference, previous, player } = require('./champions');
const { resources } = require('./scheduler');
const { play, results } = require('../tools/exhibition');
const enabled = process.env.PORYGON_CHAMPION_TESTS === '1';

test('local scores separate forfeits and unrelated policies', () => {
    const policy = { id: 'p', name: 'test' };
    const win = {
        id: 'p',
        format: 'gen9randomdoublesbattle',
        rated: false,
        trainingEligible: false,
        result: 'win',
    };
    assert.equal(results([], policy).score, null);
    const rows = [
        win,
        { ...win, result: 'draw' },
        { ...win, forfeit: true },
        { ...win, id: 'other' },
        { ...win, rated: true },
    ];
    assert.deepEqual(results(rows, policy), {
        policy: 'test',
        games: 2,
        wins: 1,
        draws: 1,
        losses: 0,
        forfeits: 1,
        score: 0.75,
    });
});

test('the original policy keeps its pool and has no reviews', async () => {
    const context = { manifest: { reference: 'original' }, pool: {} };
    const policy = await reference(context, 'run_0563');
    assert.equal(policy.pool, context.pool);
    assert.equal(policy.settings, null);
    await assert.rejects(reference(context, 'unknown'));
});

for (const [policy, rival, archive] of [
    [previous, 'run_0563', 'run_0577_adaptive_review/1_screen_champion'],
    [current, previous, 'run_0591_breadth_review/0_screen_champion'],
]) {
    test(policy + ' reproduces archived review choices', { skip: !enabled }, async () => {
        const context = await load(policy);
        const opponent = await reference(context.ctx, rival);
        const { gate } = await resources(require('./trial.json'));
        const check = () => gate.waitForCapacity(() => true);
        const { games } = await verified('models/diagnostics/' + archive + '/0_0.json');
        const draw = games[0];
        const agent = await player(context, draw.lane, draw.search, check);
        let control;
        try {
            control = await player({ ctx: context.ctx, policy: opponent }, draw.lane, draw.search, check);
            const game = await agent.game(0, null, 'native', draw.seed, draw.index, 'historical', control);
            const choices = (records) =>
                records.map((record) => [
                    record.turn,
                    record.choice,
                    record.review?.played,
                    record.review?.reason,
                    record.review?.choice,
                ]);
            assert.equal((game.result.reward + 1) / 2, draw.score);
            assert.deepEqual(choices(agent.records), choices(draw.records));
            assert.deepEqual(choices(control.records), choices(draw.control));
        } finally {
            await Promise.all([agent.close(), control?.close()]);
        }
    });
}

test('both exhibition seats finish without writing human results', { skip: !enabled }, async () => {
    const context = await load();
    context.limits = await resources(require('./trial.json'));
    for (const side of ['p1', 'p2']) {
        const match = {
            side,
            lane: 0,
            turn: 0,
            send(message) {
                if (!message.includes('|request|')) return;
                const request = JSON.parse(message.split('|request|')[1]);
                assert.equal(request.side.name, 'Trainer');
                if (!request.wait) match.streams[side === 'p1' ? 'p2' : 'p1'].write('default');
            },
        };
        const result = await play(match, context);
        assert.equal(result.policy, 'run_0591');
        assert.ok(result.decisions > 0);
        assert.ok(['win', 'loss', 'draw'].includes(result.result));
        assert.equal(result.rated, false);
    }
});
