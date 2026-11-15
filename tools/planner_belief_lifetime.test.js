'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const {createHybridFixture} = require('./fixtures/hybrid_cycle');
const {capturePosition, advancePosition, playerObservation} = require('./position_simulator');
const {PlannerBeliefs} = require('./planner_beliefs');
const {replayStep} = require('./planner_chance');

test('compatible hidden sleep counters survive as separate bounded particles with replayable paths', () => {
    const battle = createHybridFixture({changeTeams: teams => {
        [teams[0][0], teams[0][2]] = [teams[0][2], teams[0][0]];
    }});
    try {
        const opening = capturePosition(battle, 'fixture'), before = playerObservation(battle, 'p1');
        const choices = {p1: 'move 3 1, move 2', p2: 'move 3, move 3'};
        let after;
        for (let index = 1; index <= 32; ++index) {
            const next = advancePosition(opening, choices, {mode: 'sample', seed: [404, index, 3, 4]});
            if (next.observations.p1.log.some(line => line.startsWith('|-status|p2a: Snorlax|slp'))) {
                after = next.observations.p1; break;
            }
        }
        assert(after);
        const beliefs = new PlannerBeliefs({seed: [404, 1, 2, 3], particles: 4, rebuild: false,
            condition_chance: true, max_nodes: 512, max_elapsed_ms: 2000});
        beliefs.history = {observations: [before], own_choices: []};
        beliefs.worlds = [opening]; beliefs.paths.set(opening.state_json, {opening, steps: []});
        const result = beliefs.update(after, choices.p1);
        assert(result.supported); assert(result.diversified > 0); assert(result.nodes <= 512);
        assert(beliefs.worlds.length <= 4); assert.equal(result.calibrated, false);
        const counters = new Set();
        for (const position of beliefs.worlds) {
            counters.add(JSON.parse(position.state_json).sides[1].pokemon[0].statusState.time);
            const path = beliefs.paths.get(position.state_json);
            assert.equal(path.steps.length, 1); assert.deepEqual(path.opening, opening);
            assert.deepEqual(replayStep(path.opening, path.steps[0]).observations.p1, after);
        }
        assert(counters.size > 1); assert.equal(capturePosition(battle, 'fixture').state_json, opening.state_json);
    } finally { battle.destroy(); }
});

test('different replay seeds cannot fill the particle cap when there is no hidden outcome difference', () => {
    const battle = createHybridFixture();
    try {
        const opening = capturePosition(battle, 'fixture'), before = playerObservation(battle, 'p1');
        const choices = {p1: 'move 4, move 2', p2: 'move 3, move 3'};
        const after = advancePosition(opening, choices, {mode: 'sample', seed: [405, 1, 2, 3]}).observations.p1;
        const beliefs = new PlannerBeliefs({seed: [405, 4, 5, 6], particles: 4, rebuild: false,
            condition_chance: true, max_elapsed_ms: 2000});
        beliefs.history = {observations: [before], own_choices: []}; beliefs.worlds = [opening, opening];
        beliefs.paths.set(opening.state_json, {opening, steps: []});
        const result = beliefs.update(after, choices.p1);
        assert(result.supported); assert.equal(result.diversified, 0);
        assert.equal(beliefs.worlds.length, 1);
    } finally { battle.destroy(); }
});

test('a fixed build tracker cannot replace a rejected opening with sampled hidden builds', () => {
    const battle = createHybridFixture();
    try {
        const opening = capturePosition(battle, 'fixture'), initial = playerObservation(battle, 'p1');
        const beliefs = new PlannerBeliefs({seed: [392, 1, 2, 3], particles: 1, rebuild: false});
        beliefs.history = {observations: [initial], own_choices: []};
        beliefs.worlds = [opening]; beliefs.paths.set(opening.state_json, {opening, steps: []});
        const choices = {p1: 'move 4, move 2', p2: 'move 3, move 3'};
        const after = advancePosition(opening, choices, {mode: 'sample', seed: [392, 4, 5, 6]}).observations.p1;
        after.request.side.pokemon[0].condition = '999/999';
        const result = beliefs.update(after, choices.p1);
        assert.equal(result.supported, false); assert.equal(result.rebuilt, 0);
        assert.equal(beliefs.bestProposal, null); assert.deepEqual(beliefs.worlds, []);
        assert.throws(() => new PlannerBeliefs({seed: [392, 1, 2, 3], rebuild: 'false'}), /invalid bounded/);
    } finally { battle.destroy(); }
});

test('a known feasible build survives twelve independently sampled native turns with exact projections', () => {
    const battle = createHybridFixture();
    try {
        const opening = capturePosition(battle, 'fixture'), initial = playerObservation(battle, 'p1');
        const beliefs = new PlannerBeliefs({seed: [381, 1, 2, 3], particles: 1, condition_chance: true,
            max_nodes: 512, max_elapsed_ms: 2000});
        // privileged fixture construction isolated from the observation only production proposer
        beliefs.history = {observations: [initial], own_choices: []};
        beliefs.worlds = [opening]; beliefs.paths.set(opening.state_json, {opening, steps: []});
        let actual = opening;
        for (let turn = 0; turn < 12; ++turn) {
            const choices = {p1: 'move 1 1, move 2', p2: 'move 3, move 3'};
            const next = advancePosition(actual, choices, {mode: 'sample', seed: [381, turn + 101, 44, 55]});
            const result = beliefs.update(next.observations.p1, choices.p1);
            assert(result.supported, JSON.stringify({turn, result}));
            assert.equal(beliefs.paths.get(beliefs.worlds[0].state_json).steps.length, turn + 1);
            actual = next.position;
        }
        const path = beliefs.paths.get(beliefs.worlds[0].state_json);
        let verified = path.opening;
        for (const [index, step] of path.steps.entries()) {
            const next = replayStep(verified, step);
            assert.deepEqual(next.observations.p1, beliefs.history.observations[index + 1]); verified = next.position;
        }
        assert(path.steps.some(step => step.chance_model));
    } finally { battle.destroy(); }
});

test('a hidden trapping disclosure preserves a replayable same turn history step', () => {
    const battle = createHybridFixture({changeTeams: teams => {
        Object.assign(teams[1][0], {species: 'Gothitelle', ability: 'Shadow Tag',
            moves: ['protect', 'calmmind', 'psychic', 'thunderwave']});
    }});
    try {
        const opening = capturePosition(battle, 'fixture'), initial = playerObservation(battle, 'p1');
        const beliefs = new PlannerBeliefs({seed: [391, 1, 2, 3], particles: 1, condition_chance: true});
        beliefs.history = {observations: [initial], own_choices: []};
        beliefs.worlds = [opening]; beliefs.paths.set(opening.state_json, {opening, steps: []});
        battle.strictChoices = false;
        assert.equal(battle.choose('p1', 'move 4, switch 3'), false);
        const after = playerObservation(battle, 'p1');
        assert(beliefs.update(after, {rejected: 'move 4, switch 3'}).supported);
        const witness = beliefs.paths.get(beliefs.worlds[0].state_json);
        assert.equal(witness.steps.length, 1); assert(witness.steps[0].rejected_choice);
        assert.deepEqual(replayStep(opening, witness.steps[0]).observations.p1, after);
    } finally { battle.destroy(); }
});
