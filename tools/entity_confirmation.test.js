'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const {assess} = require('./entity_confirmation');

function fixture() {
    const games = [];
    for (let index = 0; index < 200; index++)
        for (const training_seed of [46401, 46402, 46403])
            for (const profile of ['initial', 'trained'])
                games.push({index, training_seed, profile, opponent: 'random', status: 'completed',
                    choice_rejections: [], result: {result: profile === 'trained' ? 'win' : 'loss'}});
    return games;
}

test('shared seed blocks contribute one uncertainty unit across training seeds', () => {
    const games = fixture();
    const result = assess(games);
    assert.equal(result.blocks, 100);
    assert.equal(result.mean_score_gain, 1);
    assert.equal(result.interval.low, 1);
    assert.equal(result.confirmed, true);
    games.forEach(game => { game.result.result = 'win'; });
    assert.equal(assess(games).confirmed, false);
});

test('incomplete duplicate and invalid games cannot confirm a gain', () => {
    const games = fixture();
    assert.throws(() => assess(games.slice(1)), /incomplete/);
    games[1] = games[0];
    assert.throws(() => assess(games), /invalid/);
    const rejected = fixture();
    rejected[0].choice_rejections.push({});
    assert.throws(() => assess(rejected), /invalid/);
});
