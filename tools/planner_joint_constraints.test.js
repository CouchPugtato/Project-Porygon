'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const {createHybridFixture} = require('./fixtures/hybrid_cycle');
const {capturePosition, advancePosition, playerObservation} = require('./position_simulator');
const {damageVariables, damageFocus, orderFocus, withInvestment, jointStatAnchors, jointDamageRelations, coupledInvestments, transitionLoss, needsHistorySearch, fitJointTransition, jointSettings} = require('./planner_joint_constraints');
const {validateHypotheticalSet} = require('./hypothesis_legality');
const {HybridPlanner} = require('./hybrid_planner');
const {replayStep} = require('./planner_chance');

const SEED = [351, 1, 2, 3];

test('experimental build history search requires an explicit conditional replay setting', () => {
    assert.equal(jointSettings({condition_chance: true}).build_history, false);
    assert.equal(jointSettings({condition_chance: true, build_history: true}).build_history, true);
    assert.throws(() => jointSettings({build_history: true}), /bounded joint/);
    assert.throws(() => jointSettings({condition_chance: true, build_history: 1}), /bounded joint/);
    assert.equal(jointSettings().candidate_pool, false);
    assert.equal(jointSettings().native_budget, false);
    assert.throws(() => jointSettings({candidate_pool: true, condition_chance: true}), /bounded joint/);
    assert.throws(() => jointSettings({native_budget: 1}), /bounded joint/);
    assert.equal(jointSettings().candidate_time_slices, false);
    assert.throws(() => jointSettings({candidate_time_slices: true}), /bounded joint/);
    assert.equal(jointSettings().causal_items, false);
    assert.throws(() => jointSettings({causal_items: true}), /bounded joint/);
    assert.equal(jointSettings().guided_damage, false);
    assert.throws(() => jointSettings({guided_damage: true, mechanics: true}), /bounded joint/);
});

test('history search targets earlier conflicts hidden durations capped healing and pending replacements', () => {
    const diagnostic = {boundary: 3, start: 0, prior: {phase: 'move'},
        actual: {log: ['|-damage|p2a: Snorlax|40/100']}, expected: {log: ['|-damage|p2a: Snorlax|41/100']}};
    assert.equal(needsHistorySearch(diagnostic, 3), false);
    assert.equal(needsHistorySearch(diagnostic, 4), true);
    assert.equal(needsHistorySearch({...diagnostic, prior: {phase: 'switch'}}, 3), true);
    assert.equal(needsHistorySearch({...diagnostic, expected: {log: ['|cant|p2a: Snorlax|slp']}}, 3), true);
    assert.equal(needsHistorySearch({...diagnostic,
        expected: {log: ['|-heal|p1a: Venusaur|300/301|[from] drain|[of] p2a: Snorlax']}}, 3), true);
    assert.equal(needsHistorySearch({...diagnostic, actual: diagnostic.expected}, 3), false);
    assert.equal(needsHistorySearch(null, 3), false);
});

test('a changed build revisits earlier hidden damage before accepting later capped healing', async () => {
    const fixture = wrong => createHybridFixture({changeTeams: teams => {
        [teams[0][0], teams[0][2]] = [teams[0][2], teams[0][0]];
        teams[0][0].moves = ['growth', 'gigadrain', 'protect', 'sleeppowder'];
        teams[0][1].moves = ['icebeam', 'protect', 'watergun', 'flipturn'];
        Object.assign(teams[1][0], {level: 50, moves: ['bellydrum', 'protect', 'amnesia', 'rest'],
            ivs: {hp: wrong ? 30 : 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31}});
        teams[1][1].ivs = {hp: 31, atk: wrong ? 0 : 31, def: 31, spa: 31, spd: 31, spe: 31};
    }});
    const actual = fixture(false), wrong = fixture(true);
    try {
        const before = playerObservation(actual, 'p1'), opening = capturePosition(actual, 'fixture');
        const position = capturePosition(wrong, 'fixture');
        const firstChoices = {p1: 'move 1, move 1 -1', p2: 'move 1, move 3'};
        const secondChoices = {p1: 'move 1, move 3 1', p2: 'move 3, move 3'};
        const choices = {p1: 'move 2 1, move 2', p2: 'move 3, move 3'};
        const first = advancePosition(opening, firstChoices, {mode: 'sample', seed: SEED});
        const seen = new Map();
        let pair;
        for (let index = 1; index < 128 && !pair; ++index) {
            const seed = [419, index, 2, 3];
            const next = advancePosition(first.position, secondChoices, {mode: 'sample', seed});
            const hp = JSON.parse(next.position.state_json).sides[1].pokemon[0].hp;
            const key = JSON.stringify(next.observations.p1), prior = seen.get(key);
            if (prior && Math.round(prior.hp / 2) !== Math.round(hp / 2)) pair = [prior, {seed, next, hp}];
            else seen.set(key, {seed, next, hp});
        }
        assert(pair, 'native damage rolls should hide different exact health behind one percentage');
        const [truth, hypothesis] = pair;
        const last = advancePosition(truth.next.position, choices, {mode: 'sample', seed: SEED});
        assert.notDeepEqual(advancePosition(hypothesis.next.position, choices,
            {mode: 'sample', seed: SEED}).observations.p1, last.observations.p1);
        const failure = {opening_position: position,
            history: {observations: [before, first.observations.p1, truth.next.observations.p1, last.observations.p1],
                own_choices: [firstChoices.p1, secondChoices.p1, choices.p1]},
            replay_steps: [{seed: SEED, choices: firstChoices}, {seed: hypothesis.seed, choices: secondChoices}],
            simulation_trace: {position, choices, expected: last.observations.p1, seed: SEED}};
        const original = structuredClone(failure);
        const settings = {mechanics: true, condition_chance: true, build_history: true, persistent: true,
            max_nodes: 2048, max_elapsed_ms: 10000, seeds: 1};
        const report = await fitJointTransition(failure, null, settings);
        assert(report.validation_gate_passed); assert(report.build_history_matches > 0);
        assert(report.build_history_improvements > 0);
        assert(report.build_history_nodes > 0 && report.build_history_nodes <= 512);
        assert(report.build_history_searches <= 4); assert(report.proposals <= settings.max_nodes);
        assert.notDeepEqual(JSON.parse(report.witness.opening.state_json).sides[1].pokemon[0].set,
            JSON.parse(position.state_json).sides[1].pokemon[0].set);
        let replay = report.witness.opening;
        for (const [index, step] of report.witness.steps.entries()) {
            const next = replayStep(replay, step);
            assert.deepEqual(next.observations.p1, failure.history.observations[index + 1]);
            replay = next.position;
        }
        assert.deepEqual(failure, original);
        assert.equal(position.state_json, capturePosition(wrong, 'fixture').state_json);
        const corrupt = structuredClone(failure);
        corrupt.history.observations[2].request.side.pokemon[0].condition = '999/999';
        const rejected = await fitJointTransition(corrupt, null, {...settings, max_nodes: 256});
        assert.equal(rejected.validation_gate_passed, false); assert.deepEqual(rejected.witnesses, []);
        assert(rejected.build_history_nodes <= 64); assert(rejected.proposals <= 256);
        const paired = await fitJointTransition(failure, null,
            {...settings, candidate_pool: true, native_budget: true});
        assert(paired.validation_gate_passed); assert(paired.candidate_history_reuses > 0);
        assert(paired.candidate_pool.entries <= 4); assert(paired.candidate_pool.bytes <= 512 * 1024);
        assert(paired.native_replays <= settings.max_nodes);
        replay = paired.witness.opening;
        for (const [index, step] of paired.witness.steps.entries()) {
            const next = replayStep(replay, step);
            assert.deepEqual(next.observations.p1, failure.history.observations[index + 1]); replay = next.position;
        }
        const invalidPaired = await fitJointTransition(corrupt, null,
            {...settings, candidate_pool: true, native_budget: true, max_nodes: 64});
        assert.equal(invalidPaired.validation_gate_passed, false);
        assert.deepEqual(invalidPaired.witnesses, []); assert(invalidPaired.native_replays <= 64);
        // a later attack introduces another build correction after the hidden healing history
        // both searches receive the same native replay ceiling including final verification
        const replacementChoices = {p2: 'switch 3, pass'};
        const replacement = advancePosition(last.position, replacementChoices, {mode: 'sample', seed: SEED});
        const finalChoices = {p1: 'move 1, move 2', p2: 'move 3 -2, move 1 1'};
        const final = advancePosition(replacement.position, finalChoices, {mode: 'sample', seed: SEED});
        const successive = structuredClone(failure);
        successive.history.observations.push(replacement.observations.p1, final.observations.p1);
        successive.history.own_choices.push(null, finalChoices.p1);
        successive.replay_steps.push({seed: SEED, choices}, {seed: SEED, choices: replacementChoices});
        successive.simulation_trace = {position, choices: finalChoices, expected: final.observations.p1, seed: SEED};
        const successiveOriginal = structuredClone(successive);
        const budget = {...settings, native_budget: true, max_nodes: 256};
        const reset = await fitJointTransition(successive, null, budget);
        const retained = await fitJointTransition(successive, null, {...budget, candidate_pool: true});
        assert.equal(reset.validation_gate_passed, false);
        assert(retained.validation_gate_passed, JSON.stringify({loss: retained.best_loss, replays: retained.native_replays}));
        assert(retained.candidate_history_reuses > 0);
        assert(reset.native_replays <= 256 && retained.native_replays <= 256);
        replay = retained.witness.opening;
        for (const [index, step] of retained.witness.steps.entries()) {
            const next = replayStep(replay, step);
            assert.deepEqual(next.observations.p1, successive.history.observations[index + 1]); replay = next.position;
        }
        assert.deepEqual(successive, successiveOriginal);
    } finally { actual.destroy(); wrong.destroy(); }
});

test('joint stat restarts preserve unrelated builds moves items and abilities within the native effort budget', () => {
    const battle = createHybridFixture();
    try {
        const sets = battle.p2.pokemon.map(mon => ({key: mon.fullname, set: structuredClone(mon.set)}));
        const original = structuredClone(sets), key = sets[0].key;
        const anchors = jointStatAnchors(sets, [{key, stat: 'hp'}, {key, stat: 'spd'}]);
        assert(anchors.length > 0 && anchors.length <= 2);
        for (const anchor of anchors) {
            assert.deepEqual(anchor.slice(1), original.slice(1));
            assert.deepEqual(anchor[0].set.moves, original[0].set.moves);
            assert.equal(anchor[0].set.item, original[0].set.item);
            assert.equal(anchor[0].set.ability, original[0].set.ability);
            assert(Object.values(anchor[0].set.evs).reduce((sum, value) => sum + value, 0) <= 508);
            assert.equal(validateHypotheticalSet(anchor[0].set), null);
        }
        assert.deepEqual(sets, original); assert.deepEqual(jointStatAnchors(sets, []), []);
    } finally { battle.destroy(); }
});

test('joint anchors do not exclude a nonanchor offensive build or replace exact native verification', async () => {
    const fixture = wrong => createHybridFixture({changeTeams: teams => {
        teams[1][0].nature = wrong ? 'Hardy' : 'Adamant';
        teams[1][0].ivs = {hp: 31, atk: wrong ? 0 : 31, def: 31, spa: 31, spd: 31, spe: 31};
        teams[1][0].evs = {hp: 1, atk: wrong ? 0 : 252};
    }});
    const actual = fixture(false), wrong = fixture(true);
    try {
        const before = playerObservation(actual, 'p1'), position = capturePosition(wrong, 'fixture');
        const choices = {p1: 'move 4, move 1 2', p2: 'move 1 2, move 2'};
        const expected = advancePosition(capturePosition(actual, 'fixture'), choices,
            {mode: 'sample', seed: SEED}).observations.p1;
        const report = await fitJointTransition({history: {observations: [before, expected], own_choices: [choices.p1]},
            simulation_trace: {position, choices, expected, seed: SEED}}, null,
        {mechanics: true, condition_chance: true, max_nodes: 2048, max_elapsed_ms: 10000, seeds: 1});
        assert(report.validation_gate_passed); assert(report.independently_verified);
        assert(report.joint_anchor_proposals > 0); assert(report.focused_proposals > 0);
        const fitted = JSON.parse(report.witness.opening.state_json).sides[1].pokemon[0].set;
        const sets = wrong.p2.pokemon.map(mon => ({key: mon.fullname, set: structuredClone(mon.set)}));
        const parameters = set => ({nature: set.nature, item: set.item, ivs: set.ivs, evs: set.evs});
        // observations can admit another legal build rather than the generating stats
        for (const anchor of jointStatAnchors(sets, [{key: sets[0].key, stat: 'atk'}]))
            assert.notDeepEqual(parameters(fitted), parameters(anchor[0].set));
        assert.equal(position.state_json, capturePosition(wrong, 'fixture').state_json);
    } finally { actual.destroy(); wrong.destroy(); }
});

test('newly revealed moves keep earlier known slots stable during whole history fitting', async () => {
    const fixture = wrong => createHybridFixture({changeTeams: teams => {
        teams[1][0].moves = ['tackle', 'protect', 'amnesia', wrong ? 'rest' : 'bellydrum'];
    }});
    const actual = fixture(false), wrong = fixture(true);
    try {
        const before = playerObservation(actual, 'p1'), position = capturePosition(wrong, 'fixture');
        const firstChoices = {p1: 'move 4, move 2', p2: 'move 3, move 3'};
        const first = advancePosition(capturePosition(actual, 'fixture'), firstChoices, {mode: 'sample', seed: SEED});
        const choices = {p1: 'move 4, move 2', p2: 'move 4, move 3'};
        const next = advancePosition(first.position, choices, {mode: 'sample', seed: SEED});
        const report = await fitJointTransition({opening_position: position,
            history: {observations: [before, first.observations.p1, next.observations.p1],
                own_choices: [firstChoices.p1, choices.p1]}, replay_steps: [{seed: SEED, choices: firstChoices}],
            simulation_trace: {position, choices, expected: next.observations.p1, seed: SEED}}, null,
        {condition_chance: true, max_nodes: 16, max_elapsed_ms: 2000, seeds: 1});
        assert(report.validation_gate_passed); assert.equal(report.witness.steps.length, 2);
        assert.equal(report.witness.steps[0].choices.p2, firstChoices.p2);
        assert.equal(JSON.parse(report.witness.opening.state_json).sides[1].pokemon[0].set.moves[2], 'amnesia');
        assert.equal(position.state_json, capturePosition(wrong, 'fixture').state_json);
    } finally { actual.destroy(); wrong.destroy(); }
});

test('healing loss grades numeric progress while preserving sources repeated events and exact acceptance', () => {
    const heal = hp => `|-heal|p2a: Snorlax|${hp}/100|[from] drain|[of] p1a: Pikachu`;
    const expected = {log: [heal(90)]}, near = {log: [heal(89)]}, far = {log: [heal(70)]};
    assert.equal(transitionLoss(expected, expected, 0), 0);
    assert(transitionLoss(near, expected, 0) > 0);
    assert(transitionLoss(near, expected, 0) < transitionLoss(far, expected, 0));
    const otherSource = {log: ['|-heal|p2a: Snorlax|90/100|[from] item: Leftovers']};
    assert(transitionLoss(otherSource, expected, 0) > transitionLoss(far, expected, 0));
    const repeated = {log: [heal(80), heal(90)]};
    assert(transitionLoss({log: [heal(80)]}, repeated, 0) > transitionLoss(near, expected, 0));
    assert(transitionLoss({...expected, request: {corrupted: true}}, expected, 0) > 0);
});

test('a capped drain mismatch focuses hidden victim health and verifies both native boundaries', async () => {
    const fixture = wrong => createHybridFixture({changeTeams: teams => {
        [teams[0][0], teams[0][2]] = [teams[0][2], teams[0][0]];
        teams[0][0].moves = ['growth', 'gigadrain', 'protect', 'sleeppowder'];
        teams[0][1].moves[0] = 'icebeam';
        Object.assign(teams[1][0], {level: 50, moves: ['bellydrum', 'protect', 'amnesia', 'rest'],
            ivs: {hp: wrong ? 23 : 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31}});
    }});
    const actual = fixture(false), wrong = fixture(true);
    try {
        const before = playerObservation(actual, 'p1'), opening = capturePosition(actual, 'fixture');
        const position = capturePosition(wrong, 'fixture');
        assert.deepEqual(playerObservation(wrong, 'p1'), before);
        const firstChoices = {p1: 'move 1, move 1 -1', p2: 'move 1, move 2'};
        const first = advancePosition(opening, firstChoices, {mode: 'sample', seed: SEED});
        const wrongFirst = advancePosition(position, firstChoices, {mode: 'sample', seed: SEED});
        assert.deepEqual(wrongFirst.observations.p1, first.observations.p1);
        const choices = {p1: 'move 2 1, move 2', p2: 'move 3, move 3'};
        const next = advancePosition(first.position, choices, {mode: 'sample', seed: SEED});
        const incorrect = advancePosition(wrongFirst.position, choices, {mode: 'sample', seed: SEED});
        const focused = damageFocus(first.observations.p1, incorrect.observations.p1, next.observations.p1);
        assert(focused.some(variable => variable.key === 'p2: Snorlax' && variable.stat === 'hp'));
        const history = {observations: [before, first.observations.p1, next.observations.p1],
            own_choices: [firstChoices.p1, choices.p1]};
        const report = await fitJointTransition({history, opening_position: position,
            replay_steps: [{seed: SEED, choices: firstChoices}],
            simulation_trace: {position, choices, expected: next.observations.p1, seed: SEED}}, null,
        {mechanics: true, condition_chance: true, persistent: true, max_nodes: 2048, max_elapsed_ms: 10000, seeds: 1});
        assert(report.validation_gate_passed); assert(report.focused_proposals + report.joint_anchor_improvements > 0);
        assert.equal(report.witness.steps.length, 2); assert(report.independently_verified);
        assert.equal(report.witness.steps[0].choices.p2, firstChoices.p2);
        assert.equal(report.witness.steps[1].choices.p2, choices.p2);
        assert.deepEqual(JSON.parse(report.witness.opening.state_json).sides[1].pokemon.map(mon => mon.set.moves),
            JSON.parse(position.state_json).sides[1].pokemon.map(mon => mon.set.moves));
        assert.equal(position.state_json, capturePosition(wrong, 'fixture').state_json);
    } finally { actual.destroy(); wrong.destroy(); }
});

test('a redirected known command motivates legal hidden ability changes before unrelated stat grids', async () => {
    const fixture = redirect => createHybridFixture({changeTeams: teams => {
        [teams[1][0], teams[1][2]] = [teams[1][2], teams[1][0]];
        teams[0][0].ability = redirect ? 'Lightning Rod' : 'Static';
    }});
    const actual = fixture(false), wrong = fixture(true);
    try {
        const before = playerObservation(actual, 'p2'), position = capturePosition(wrong, 'fixture');
        assert.deepEqual(playerObservation(wrong, 'p2'), before);
        const choices = {p1: 'move 4, move 2', p2: 'move 4 -2, move 3'};
        const expected = advancePosition(capturePosition(actual, 'fixture'), choices,
            {mode: 'sample', seed: SEED}).observations.p2;
        const incorrect = advancePosition(position, choices, {mode: 'sample', seed: SEED}).observations.p2;
        assert.notDeepEqual(incorrect, expected);
        const report = await fitJointTransition({history: {observations: [before, expected], own_choices: [choices.p2]},
            simulation_trace: {position, choices, expected, seed: SEED}}, null,
        {mechanics: true, condition_chance: true, max_nodes: 512, max_elapsed_ms: 5000, seeds: 1});
        assert(report.validation_gate_passed); assert(report.focused_ability_proposals > 0);
        assert.equal(report.coupled_proposals, 0); assert.equal(report.mechanical_proposals, 0);
        assert.equal(report.witness.steps[0].choices.p2, choices.p2);
        assert.equal(position.state_json, capturePosition(wrong, 'fixture').state_json);
    } finally { actual.destroy(); wrong.destroy(); }
});

test('order proposals focus the conflicting hidden actor without treating target changes as speed evidence', () => {
    const before = {side: 'p1', log: ['|turn|1']};
    const expected = {log: [...before.log, '|move|p1a: Pikachu|Thunderbolt|p2a: Snorlax']};
    const actual = {log: [...before.log, '|cant|p2b: Bronzong|slp']};
    assert.deepEqual(orderFocus(before, actual, expected), [{key: 'p2: Bronzong', stat: 'spe'}]);
    actual.log[1] = '|move|p1a: Pikachu|Thunderbolt|p2b: Bronzong';
    assert.deepEqual(orderFocus(before, actual, expected), []);
    actual.log[1] = '|-damage|p2a: Snorlax|90/100';
    assert.deepEqual(orderFocus(before, actual, expected), []);
    assert.deepEqual(orderFocus(before, expected, expected), []);
});

test('focused speed fitting repairs native action order before spending the budget on unrelated bulk', async () => {
    const fixture = slow => createHybridFixture({changeTeams: teams => {
        Object.assign(teams[1][0], {species: 'Venusaur', ability: 'Overgrow', teraType: 'Grass',
            ivs: {hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: slow ? 0 : 31}});
    }});
    const actual = fixture(false), wrong = fixture(true);
    try {
        const before = playerObservation(actual, 'p1'), position = capturePosition(wrong, 'fixture');
        assert.deepEqual(playerObservation(wrong, 'p1'), before);
        const choices = {p1: 'move 4, move 1 1', p2: 'move 1 2, move 2'};
        const expected = advancePosition(capturePosition(actual, 'fixture'), choices,
            {mode: 'sample', seed: SEED}).observations.p1;
        const incorrect = advancePosition(position, choices, {mode: 'sample', seed: SEED}).observations.p1;
        assert(orderFocus(before, incorrect, expected).length > 0);
        const report = await fitJointTransition({history: {observations: [before, expected], own_choices: [choices.p1]},
            simulation_trace: {position, choices, expected, seed: SEED}}, null,
        {mechanics: true, condition_chance: true, max_nodes: 512, max_elapsed_ms: 5000, seeds: 1});
        assert(report.validation_gate_passed); assert(report.focused_speed_proposals > 0);
        assert.equal(report.coupled_proposals, 0); assert.equal(report.mechanical_proposals, 0);
        assert(report.proposals <= 512); assert.equal(position.state_json, capturePosition(wrong, 'fixture').state_json);
    } finally { actual.destroy(); wrong.destroy(); }
});

test('focused fitting reassesses action order after repairing an earlier hidden damage conflict', async () => {
    const fixture = wrong => createHybridFixture({changeTeams: teams => {
        Object.assign(teams[1][0], {species: 'Pikachu', ability: 'Static', teraType: 'Electric',
            moves: ['quickattack', 'protect', 'thunderbolt', 'thunderwave'],
            ivs: {hp: 31, atk: wrong ? 0 : 31, def: 31, spa: 31, spd: 31, spe: 31}});
        Object.assign(teams[1][1], {species: 'Venusaur', ability: 'Overgrow', teraType: 'Grass', gender: 'M',
            moves: ['tackle', 'protect', 'gigadrain', 'sleeppowder'],
            ivs: {hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: wrong ? 0 : 31}});
    }});
    const actual = fixture(false), wrong = fixture(true);
    try {
        const before = playerObservation(actual, 'p1'), position = capturePosition(wrong, 'fixture');
        assert.deepEqual(playerObservation(wrong, 'p1'), before);
        const choices = {p1: 'move 4, move 1 2', p2: 'move 1 2, move 1 2'};
        const expected = advancePosition(capturePosition(actual, 'fixture'), choices,
            {mode: 'sample', seed: SEED}).observations.p1;
        const incorrect = advancePosition(position, choices, {mode: 'sample', seed: SEED}).observations.p1;
        assert(damageFocus(before, incorrect, expected).length > 0);
        const report = await fitJointTransition({history: {observations: [before, expected], own_choices: [choices.p1]},
            simulation_trace: {position, choices, expected, seed: SEED}}, null,
        {mechanics: true, condition_chance: true, max_nodes: 2048, max_elapsed_ms: 10000, seeds: 1});
        assert(report.validation_gate_passed); assert(report.focused_proposals + report.joint_anchor_improvements > 0);
        assert(report.focused_speed_proposals > 0); assert.equal(report.coupled_proposals, 0);
        assert(report.focused_proposals + report.focused_speed_proposals <= 32);
        assert.equal(position.state_json, capturePosition(wrong, 'fixture').state_json);
    } finally { actual.destroy(); wrong.destroy(); }
});

test('focused damage proposals distinguish hidden offense and bulk without inferring from unrelated events', () => {
    const before = {side: 'p1', log: ['|turn|1']};
    const expected = {log: [...before.log, '|move|p2a: Snorlax|Tackle|p1a: Pikachu',
        '|-damage|p1a: Pikachu|90/211']};
    const actual = structuredClone(expected); actual.log[2] = '|-damage|p1a: Pikachu|91/211';
    assert.deepEqual(damageFocus(before, actual, expected), [{key: 'p2: Snorlax', stat: 'atk'}]);
    const outgoing = {log: [...before.log, '|move|p1a: Pikachu|Thunderbolt|p2a: Snorlax',
        '|-damage|p2a: Snorlax|90/100']};
    const wrongBulk = structuredClone(outgoing); wrongBulk.log[2] = '|-damage|p2a: Snorlax|91/100';
    assert.deepEqual(damageFocus(before, wrongBulk, outgoing),
        [{key: 'p2: Snorlax', stat: 'hp'}, {key: 'p2: Snorlax', stat: 'spd'}]);
    actual.log[2] = '|-crit|p1a: Pikachu';
    assert.deepEqual(damageFocus(before, actual, expected), []);
    assert.deepEqual(damageFocus(before, expected, expected), []);
    const reordered = structuredClone(expected); reordered.log[1] = '|move|p1a: Pikachu|Thunderbolt|p2a: Snorlax';
    assert.deepEqual(damageFocus(before, reordered, expected), []);
});

test('joint fitting conditions compound secondary effects before changing an already compatible build', async () => {
    const battle = createHybridFixture({seed: [52576, 7824, 48209, 44704]});
    try {
        const opening = capturePosition(battle, 'fixture'), before = playerObservation(battle, 'p1');
        const choices = {p1: 'move 1 -2 terastallize, move 1 1', p2: 'move 4, move 1 1 terastallize'};
        const expected = advancePosition(opening, choices,
            {mode: 'sample', seed: [11618, 39048, 13199, 45528]}).observations.p1;
        const result = await fitJointTransition({history: {observations: [before, expected], own_choices: [choices.p1]},
            simulation_trace: {position: opening, choices, expected, seed: [58866, 54388, 27113, 17548]}},
        null, {condition_chance: true, max_nodes: 512, max_elapsed_ms: 2000, seeds: 1});
        assert(result.validation_gate_passed); assert.equal(result.seed_attempts, 1);
        assert.equal(result.witnesses[0].native_seed_witness, false);
        assert(result.proposals <= 512);
    } finally { battle.destroy(); }
});

test('opponent friendly fire couples unknown offense and bulk without changing observed friendly stats', () => {
    const before = {side: 'p1', log: []};
    const after = {side: 'p1', log: ['|move|p2a: Snorlax|Tackle|p2b: Bronzong',
        '|-damage|p2b: Bronzong|80/100', '|move|p2a: Snorlax|Tackle|p1a: Pikachu',
        '|-damage|p1a: Pikachu|100/211']};
    const relations = jointDamageRelations([before, after]);
    assert.deepEqual(relations, [{attacker: 'p2: Snorlax', defender: 'p2: Bronzong', offense: 'atk', defense: 'def'}]);
    const battle = createHybridFixture();
    try {
        const sets = [...battle.p2.pokemon, battle.p1.active[0]].map(mon => ({key: mon.fullname, set: structuredClone(mon.set)}));
        const stats = ['hp', 'atk', 'def', 'spa', 'spd', 'spe'];
        for (const entry of sets) {
            entry.set.ivs = Object.fromEntries(stats.map(stat => [stat, 31]));
            entry.set.evs = Object.fromEntries(stats.map(stat => [stat, 0]));
            entry.set.evs.hp = 1;
        }
        sets[0].set.evs.atk = 128; sets[1].set.evs.def = 128; sets[1].set.evs.hp = 128;
        const original = structuredClone(sets), proposals = coupledInvestments(sets, relations);
        assert(proposals.length > 0 && proposals.length <= 128);
        assert(proposals.some(proposal => proposal[0].set.evs.atk !== original[0].set.evs.atk &&
            proposal[1].set.evs.def !== original[1].set.evs.def));
        for (const proposal of proposals) {
            assert.deepEqual(proposal.at(-1), original.at(-1));
            for (const entry of proposal) assert.equal(validateHypotheticalSet(entry.set), null);
        }
        assert.deepEqual(sets, original);
    } finally { battle.destroy(); }
});

function control(battle) {
    const before = playerObservation(battle, 'p1'), position = capturePosition(battle, 'fixture');
    const choices = {p1: 'move 1 1, move 2', p2: 'move 3, move 3'};
    const expected = advancePosition(position, choices, {mode: 'sample', seed: SEED}).observations.p1;
    return {history: {observations: [before, expected], own_choices: [choices.p1]},
        simulation_trace: {position, choices, expected, seed: SEED}};
}

test('joint fit preserves a known complete transition and records a reproducible native witness', async () => {
    const battle = createHybridFixture();
    try {
        const failure = control(battle), original = structuredClone(failure);
        const report = await fitJointTransition(failure, null, {max_nodes: 1, seeds: 1});
        assert(report.validation_gate_passed); assert(report.independently_verified);
        assert.equal(report.native_replays, 2); assert.equal(report.best_loss, 0);
        const result = advancePosition(report.witness.opening, report.witness.choices,
            {mode: 'sample', seed: report.witness.seed});
        assert.deepEqual(result.observations.p1, failure.simulation_trace.expected);
        assert.deepEqual(result.position, report.witness.position);
        assert.deepEqual(failure, original);
    } finally { battle.destroy(); }
});

test('native replay limits include independent verification and never publish an unchecked match', async () => {
    const battle = createHybridFixture();
    try {
        const failure = control(battle);
        const insufficient = await fitJointTransition(failure, null, {native_budget: true, max_nodes: 1, seeds: 1});
        assert.equal(insufficient.native_replays, 1); assert.equal(insufficient.validation_gate_passed, false);
        assert.deepEqual(insufficient.witnesses, []);
        const enough = await fitJointTransition(failure, null, {native_budget: true, max_nodes: 2, seeds: 1});
        assert.equal(enough.native_replays, 2); assert(enough.validation_gate_passed);
        const sharedProof = await fitJointTransition(failure, null, {native_budget: true, max_nodes: 2, seeds: 4,
            mechanics: true, condition_chance: true, candidate_pool: true, candidate_time_slices: true});
        assert(sharedProof.validation_gate_passed); assert.equal(sharedProof.native_replays, 2);
        const corrupt = structuredClone(failure);
        corrupt.history.observations.at(-1).request.side.pokemon[0].condition = '999/999';
        const alternatives = await fitJointTransition(corrupt, null, {native_budget: true,
            candidate_pool: true, condition_chance: true, mechanics: true, max_nodes: 16, seeds: 4});
        assert(alternatives.seed_attempts > 1); assert(alternatives.candidate_roots > 0);
        assert(alternatives.native_replays <= 16); assert.equal(alternatives.validation_gate_passed, false);
        assert.deepEqual(alternatives.witnesses, []);
    } finally { battle.destroy(); }
});

test('time slices reach alternate build histories before the unchanged total deadline', async () => {
    const battle = createHybridFixture();
    try {
        const failure = control(battle);
        failure.history.observations.at(-1).request.side.pokemon[0].condition = '999/999';
        const original = structuredClone(failure);
        const settings = {mechanics: true, condition_chance: true, candidate_pool: true,
            native_budget: true, max_nodes: 8192, max_elapsed_ms: 1000, seeds: 4};
        let ticks = 0;
        const unsliced = await fitJointTransition(failure, null, settings, () => true, () => ticks++);
        ticks = 0;
        const sliced = await fitJointTransition(failure, null, {...settings, candidate_time_slices: true},
            () => true, () => ticks++);
        assert.equal(unsliced.candidate_roots, 0);
        assert(sliced.candidate_roots > 1); assert(sliced.candidate_distinct_roots > 1);
        assert(sliced.candidate_time_yields > 1); assert(sliced.candidate_attempts.length > 1);
        assert(sliced.candidate_attempts[0].time_allowance_ms <= 250);
        assert(sliced.candidate_attempts.every(attempt => attempt.time_allowance_ms > 0));
        assert.equal(sliced.validation_gate_passed, false); assert.deepEqual(sliced.witnesses, []);
        assert(sliced.native_replays <= settings.max_nodes);
        assert.deepEqual(failure, original);
        const expired = await fitJointTransition(failure, null, {...settings, candidate_time_slices: true},
            () => false);
        assert.equal(expired.native_replays, 0); assert.deepEqual(expired.witnesses, []);
    } finally { battle.destroy(); }
});

test('numeric loss cannot accept a reordered log or a corrupted private request', async () => {
    const battle = createHybridFixture();
    try {
        const failure = control(battle), expected = failure.simulation_trace.expected;
        const changed = structuredClone(expected);
        changed.request.side.pokemon[0].condition = '999/999';
        assert(transitionLoss(changed, expected, 0) > 0);
        const reordered = structuredClone(expected); reordered.log.reverse();
        assert(transitionLoss(reordered, expected, 0) > 0);
        failure.simulation_trace.expected = changed; failure.history.observations[1] = changed;
        const report = await fitJointTransition(failure, null, {max_nodes: 8, seeds: 1});
        assert.equal(report.validation_gate_passed, false); assert.equal(report.witness, null);
    } finally { battle.destroy(); }
});

test('damage variables include incoming offense and outgoing defenses without changing observed friendly stats', () => {
    const before = {side: 'p1', log: []};
    const after = {log: ['|move|p1a: Latios|Luster Purge|p2a: Chesnaught',
        '|-damage|p2a: Chesnaught|5/100', '|move|p2b: Whiscash|Icy Wind|p1a: Latios',
        '|-damage|p1a: Latios|206/256', '|-damage|p1b: Gyarados|257/283']};
    assert.deepEqual(damageVariables(before, after), [{key: 'p2: Chesnaught', stat: 'hp'},
        {key: 'p2: Chesnaught', stat: 'spd'}, {key: 'p2: Whiscash', stat: 'spa'},
        {key: 'p2: Whiscash', stat: 'spe'}]);
    assert.deepEqual(damageVariables(before, {log: ['|move|p1a: Chansey|Seismic Toss|p2a: Target',
        '|-damage|p2a: Target|50/100']}), []);
});

test('investment updates preserve unrelated hypotheses and reject the total effort budget overflow', () => {
    const sets = [{key: 'p2: Target', set: {ivs: {hp: 31, spa: 31}, evs: {hp: 252, spa: 0, spe: 252}}}];
    const original = structuredClone(sets), variable = {key: 'p2: Target', stat: 'spa'};
    assert.equal(withInvestment(sets, variable, 94), null);
    const proposal = withInvestment(sets, variable, 32);
    assert.equal(proposal[0].set.evs.spa, 4); assert.deepEqual(sets, original);
    assert.equal(proposal[0].set.evs.spe, 252);
});

test('joint fitting corrects a wrong hidden defensive hypothesis rather than merely replaying a supplied match', async () => {
    const actual = createHybridFixture({changeTeams: teams => {
        teams[1][0].ivs = {hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31};
        teams[1][0].evs = {hp: 252, spd: 252, spe: 1};
    }});
    const wrong = createHybridFixture({changeTeams: teams => {
        teams[1][0].ivs = {hp: 0, atk: 31, def: 31, spa: 31, spd: 0, spe: 31};
        teams[1][0].evs = {spe: 1};
    }});
    try {
        const failure = control(actual);
        assert.deepEqual(playerObservation(actual, 'p1'), playerObservation(wrong, 'p1'));
        failure.simulation_trace.position = capturePosition(wrong, 'fixture');
        const incorrect = advancePosition(failure.simulation_trace.position, failure.simulation_trace.choices,
            {mode: 'sample', seed: SEED});
        assert.notDeepEqual(incorrect.observations.p1, failure.simulation_trace.expected);
        const original = structuredClone(failure);
        const report = await fitJointTransition(failure, null, {max_nodes: 256, seeds: 2});
        assert(report.validation_gate_passed); assert(report.proposals > 1);
        assert.notEqual(report.witness.opening.state_json, failure.simulation_trace.position.state_json);
        assert.deepEqual(failure, original);
    } finally { actual.destroy(); wrong.destroy(); }
});

test('joint reconstruction retains explicit proposal and time limits', async () => {
    await assert.rejects(fitJointTransition({}, null, {max_nodes: 8193}), /bounded/);
    await assert.rejects(fitJointTransition({}, null, {max_elapsed_ms: 60001}), /bounded/);
    await assert.rejects(fitJointTransition({}, null, {max_boundaries: 129}), /bounded/);
});

test('joint fitting refuses observations or accepted choices detached from the captured history', async () => {
    const battle = createHybridFixture();
    try {
        const failure = control(battle);
        failure.history.own_choices[0] = 'move 2, move 2';
        await assert.rejects(fitJointTransition(failure, null), /accepted choice/);
        const other = control(battle);
        other.history.observations[0].request.side.pokemon[0].condition = '999/999';
        await assert.rejects(fitJointTransition(other, null), /initial observation/);
    } finally { battle.destroy(); }
});

test('opt in planner recovery adopts only complete verified worlds and respects the requested particle cap', async () => {
    const battle = createHybridFixture();
    try {
        const failure = control(battle), view = failure.simulation_trace.expected;
        const planner = new HybridPlanner({seed: SEED, reconstruction: {max_nodes: 1, seeds: 1},
            search: {max_nodes: 1, max_elapsed_ms: 1}}, () => 'move 2, move 2');
        planner.beliefs.update = () => {
            planner.beliefs.history = failure.history; planner.beliefs.firstFailure = failure;
            return {supported: false, nodes: 0, elapsed_seconds: 0, particles: 0, rejections: {}};
        };
        const decision = await planner.decide(view, failure.history.own_choices[0]);
        assert(decision.belief.joint_reconstructed);
        assert.equal(planner.beliefs.worlds.length, 1);
        assert.equal(planner.stats.reconstructed_particles, 1);
        assert.equal(JSON.parse(planner.beliefs.worlds[0].state_json).sides.length, 2);
        assert.equal(planner.stats.reconstruction_attempts, 1);
        await planner.decide(view, failure.history.own_choices[0]);
        assert.equal(planner.stats.reconstruction_attempts, 1);
        const ordinary = new HybridPlanner({seed: SEED}, () => 'move 2, move 2');
        assert.equal(ordinary.reconstruction, null);
    } finally { battle.destroy(); }
});

test('opt in recovery refuses a forged private request and leaves the belief pool empty', async () => {
    const battle = createHybridFixture();
    try {
        const failure = control(battle), view = failure.simulation_trace.expected;
        view.request.side.pokemon[0].condition = '999/999';
        const planner = new HybridPlanner({seed: SEED, reconstruction: {max_nodes: 2, seeds: 1}}, () => 'move 2, move 2');
        planner.beliefs.update = () => {
            planner.beliefs.history = failure.history; planner.beliefs.firstFailure = failure;
            return {supported: false, nodes: 0, elapsed_seconds: 0, particles: 0, rejections: {}};
        };
        const decision = await planner.decide(view, failure.history.own_choices[0]);
        assert.equal(decision.source, 'fallback'); assert.equal(planner.beliefs.worlds.length, 0);
        assert.equal(planner.stats.reconstructed_particles, 0);
    } finally { battle.destroy(); }
});

test('multi turn joint fitting independently verifies every earlier boundary and rejects a corrupted prefix', async () => {
    const battle = createHybridFixture();
    try {
        const failure = control(battle), trace = failure.simulation_trace;
        const first = advancePosition(trace.position, trace.choices, {mode: 'sample', seed: SEED});
        const seed = [367, 4, 5, 6];
        const last = advancePosition(first.position, trace.choices, {mode: 'sample', seed});
        failure.opening_position = trace.position;
        failure.replay_steps = [{choices: trace.choices, seed: SEED}];
        failure.history.observations.push(last.observations.p1);
        failure.history.own_choices.push(trace.choices.p1);
        failure.simulation_trace = {...trace, position: first.position, seed, expected: last.observations.p1};
        const original = structuredClone(failure);
        const report = await fitJointTransition(failure, null, {max_nodes: 1, seeds: 1});
        assert(report.validation_gate_passed); assert.equal(report.matched_boundaries, 2);
        assert.equal(report.witness.steps.length, 2); assert.deepEqual(failure, original);
        failure.history.observations[1].request.side.pokemon[0].condition = '999/999';
        const rejected = await fitJointTransition(failure, null, {max_nodes: 16, seeds: 1});
        assert.equal(rejected.validation_gate_passed, false); assert.equal(rejected.witness, null);
        const lastCorrupt = structuredClone(original);
        lastCorrupt.history.observations[2].request.side.pokemon[0].condition = '999/999';
        lastCorrupt.simulation_trace.expected = lastCorrupt.history.observations[2];
        const cached = await fitJointTransition(lastCorrupt, null, {max_nodes: 8, seeds: 1, persistent: true});
        assert.equal(cached.validation_gate_passed, false);
        assert(cached.prefix_cache_hits > 0); assert(cached.opening_cache_hits > 0);
        assert(cached.native_replays <= cached.proposals + 1);
    } finally { battle.destroy(); }
});

test('a newly revealed reserve replaces only an unobserved root proposal before full native replay', async () => {
    const actual = createHybridFixture();
    const hypothesis = createHybridFixture({changeTeams: teams => {
        Object.assign(teams[1][2], {species: 'Bulbasaur', name: 'Unrevealed 1', ability: 'Overgrow',
            moves: ['tackle', 'protect', 'growl', 'vinewhip'], gender: 'M'});
    }});
    try {
        const before = playerObservation(actual, 'p1');
        assert.deepEqual(before, playerObservation(hypothesis, 'p1'));
        const position = capturePosition(hypothesis, 'fixture');
        const choices = {p1: 'move 1 1, move 2', p2: 'switch 3, move 3'};
        const expected = advancePosition(capturePosition(actual, 'fixture'), choices, {mode: 'sample', seed: SEED}).observations.p1;
        const failure = {history: {observations: [before, expected], own_choices: [choices.p1]},
            simulation_trace: {position, choices, expected, seed: SEED}};
        const original = structuredClone(failure);
        const report = await fitJointTransition(failure, null, {max_nodes: 512, seeds: 4});
        assert(report.validation_gate_passed, JSON.stringify({loss: report.best_loss, reason: report.reason}));
        assert.equal(report.witness.position.origin, 'belief-sample'); assert.deepEqual(failure, original);
        const decoded = JSON.parse(report.witness.opening.state_json);
        assert(decoded.sides[1].pokemon.some(mon => mon.set.species === 'Clefable'));
        assert(!decoded.sides[1].pokemon.some(mon => mon.set.species === 'Bulbasaur'));
    } finally { actual.destroy(); hypothesis.destroy(); }
});

test('revealed friendly illusion makes opponent reconstruction abstain instead of aborting the live battle', async () => {
    const battle = createHybridFixture({changeTeams: teams => {
        Object.assign(teams[0][0], {species: 'Zoroark-Hisui', ability: 'Illusion', gender: 'M',
            moves: ['shadowball', 'protect', 'nastyplot', 'flamethrower']});
        teams[1][0].moves[0] = 'crunch';
        Object.assign(teams[1][1], {species: 'Regieleki', ability: 'Transistor', gender: 'N',
            moves: ['thunderbolt', 'protect', 'explosion', 'charge']});
    }});
    try {
        const before = playerObservation(battle, 'p1'), opening = capturePosition(battle, 'fixture');
        const choices = {p1: 'move 3, move 2', p2: 'move 1 1, move 3'};
        const first = advancePosition(opening, choices, {mode: 'sample', seed: SEED});
        assert(first.observations.p1.log.some(line => line.includes('|Illusion')));
        assert.equal(first.observations.p1.request.wait, true);
        assert.deepEqual(first.pending_sides, ['p2']);
        const replacement = {p2: 'pass, switch 3'};
        const seed = [376, 4, 5, 6], last = advancePosition(first.position, replacement, {mode: 'sample', seed});
        const failure = {opening_position: opening, replay_steps: [{seed: SEED, choices}],
            history: {observations: [before, first.observations.p1, last.observations.p1], own_choices: [choices.p1, null]},
            simulation_trace: {position: first.position, choices: replacement, seed, expected: last.observations.p1}};
        const original = structuredClone(failure);
        const report = await fitJointTransition(failure, null, {max_nodes: 4, seeds: 1});
        assert.equal(report.validation_gate_passed, false); assert(report.unsupported_opponent_requests > 0);
        assert.equal(report.witness, null); assert.deepEqual(failure, original);
    } finally { battle.destroy(); }
});
