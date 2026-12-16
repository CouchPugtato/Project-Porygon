'use strict';

const assert = require('node:assert/strict');
const test = require('node:test');
const {pool} = require('./entity_teams');
const {curriculum} = require('./entity_curriculum');
const {opponentAt} = require('./entity_scale');
const {select} = require('./entity_diversity');

test('all stages balance species and keep new confirmation species isolated', () => {
    const {stages, teams} = curriculum();
    const species = group => group.flat().map(p => p.species);
    const known = new Set(species(pool()));
    for (const stage of stages) {
        const entries = species(stage.teams);
        assert.equal(new Set(entries).size, 48);
        for (const name of new Set(entries)) {
            assert.equal(entries.filter(n => n === name).length, 2);
            known.add(name);
        }
    }
    const held = new Set(species(teams.slice(24)));
    assert.equal(held.size, 12);
    assert.ok([...held].every(name => !known.has(name)));
});

test('opponent shares preserve both sides of each pair', () => {
    for (const percent of [0,10,20,30]) {
        let tactical = 0;
        for (let i = 0; i < 200; i += 2) {
            assert.equal(opponentAt(i, percent), opponentAt(i + 1, percent));
            if (opponentAt(i, percent) === 'tactical') tactical++;
        }
        assert.equal(tactical, percent);
    }
});

test('selection uses shared development performance and earlier ties', () => {
    const row = (decisions, wins) => ({models: [{decisions}],
        development: Array.from({length: 6}, () => ({wins, draws: 0, games: 64}))});
    assert.equal(select([row(150000, 40), row(125000, 40), row(175000, 30)]).decisions, 125000);
});
