'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { shortlist, candidateWidth } = require('./candidate_pool');
const { actionScores } = require('./reply_model');

const commands = ['move 1 1, move 1 2', 'move 1 2, move 1 2', 'switch 3, move 1 2',
    'move 2, move 3 1', 'move 1 2, switch 4', 'move 4 1, move 2'];
const position = { commands };
const rows = commands.map((command, index) => ({
    command, family: index < 2 ? 'same' : command, kind: index < 2 ? 'attack' : 'alternative',
    tactical: 10 - index, hybrid: 10 - index, uncertainty: index
}));

test('shortlists preserve the played command and diversify across actions', () => {
    assert.deepEqual(shortlist(position, rows, 'tactical', 2), commands.slice(0, 2));
    const diverse = shortlist(position, rows, 'diverse', 4);
    assert.equal(diverse[0], commands[0]);
    assert.ok(diverse.includes(commands[2]));
    assert.equal(new Set(diverse).size, 4);
    assert.ok(shortlist(position, rows, 'explore', 4).includes(commands.at(-1)));
    assert.deepEqual(shortlist(position, [], 'hybrid', 4), commands.slice(0, 4));
    assert.throws(() => shortlist(position, rows, 'missing', 4));
});

test('competitive actions determine width and proposal scores use shared parameters', () => {
    for (const [size, width] of [[1, 4], [7, 8], [14, 16], [23, 32]])
        assert.equal(candidateWidth(Array(size).fill({ hybrid: 1 })), width);
    const weights = Array(300).fill(0);
    weights[0] = weights[24] = 1;
    const first = Array(23).fill(0);
    const second = [1, ...first.slice(1)];
    assert.deepEqual(actionScores([first, second], { weights, temperature: 1 }), [0, Math.tanh(1)]);
    assert.throws(() => actionScores([[0]], { weights, temperature: 1 }));
});

test('forced recharge without a target remains a valid proposal', async () => {
    const { proposals } = require('./candidate_pool');
    const pokemon = ['Pikachu', 'Raichu'].map(details => ({
        active: true, details, condition: '200/200', moves: ['thunderbolt'],
        stats: { atk: 120, def: 120, spa: 120, spd: 120, spe: 150 }
    }));
    const view = {
        side: 'p1',
        log: ['|switch|p1a: Pikachu|Pikachu|200/200', '|switch|p1b: Raichu|Raichu|200/200',
            '|switch|p2a: Squirtle|Squirtle|100/100', '|switch|p2b: Bulbasaur|Bulbasaur|100/100', '|turn|2'],
        request: {
            side: { id: 'p1', pokemon },
            active: [{ moves: [{ id: 'recharge' }] }, { moves: [{ id: 'thunderbolt' }] }]
        }
    };
    const command = '/choose move 1, move 1 1';
    const rows = await proposals(view, [{ command, logp: 0 }], { score: async () => ['0 0 0'] });
    assert.equal(rows[0].command, command);
    assert.ok(rows[0].vector.every(Number.isFinite));
});
