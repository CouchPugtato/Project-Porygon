'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const {createHybridFixture} = require('./fixtures/hybrid_cycle');
const {capturePosition, advancePosition} = require('./position_simulator');
const {rollReplay, diagnoseRolls, redirectAlternatives, itemConflictAlternatives, damageInvestmentHints, mechanicalAlternatives, investmentRanges} = require('./planner_mechanics');
const {fitJointTransition} = require('./planner_joint_constraints');
const {observeBeliefs} = require('./belief_state');
const {playerObservation} = require('./position_simulator');

const SEED = [378, 1, 2, 3];
const choices = {p1: 'move 1 1, move 2', p2: 'move 3, move 3'};
const budget = () => ({available: () => true, consume() {}});
const loss = (actual, expected) => Number(JSON.stringify(actual) !== JSON.stringify(expected));

test('damage hints use current friendly health and propose bounded stats in the observed direction', () => {
    const sets = [{key: 'p2: Snorlax', set: {species: 'Snorlax', level: 100, nature: 'Hardy',
        ivs: {atk: 16}, evs: {hp: 1}}}], original = structuredClone(sets);
    const variables = [{key: 'p2: Snorlax', stat: 'atk'}, {key: 'p2: Snorlax', stat: 'spe'}];
    const before = {log: ['|switch|p1a: Pikachu|Pikachu|100/100'],
        request: {side: {pokemon: [{ident: 'p1: Pikachu', condition: '90/100'}]}}};
    const prefix = [...before.log, '|move|p2a: Snorlax|Tackle|p1a: Pikachu'];
    const expected = {log: [...prefix, '|-damage|p1a: Pikachu|79/100']};
    const actual = {log: [...prefix, '|-damage|p1a: Pikachu|80/100']};
    const hints = damageInvestmentHints(sets, variables, before, actual, expected);
    assert.equal(hints.length, 1); assert.equal(hints[0].stat, 'atk');
    assert.equal(hints[0].values[0], 40);
    assert(hints[0].values.every(value => value > 16 && value <= 94));
    assert.deepEqual(sets, original);
    const lower = damageInvestmentHints(sets, variables, before, expected, actual);
    assert(lower[0].values.every(value => value < 16));
    assert.deepEqual(damageInvestmentHints(sets, variables, before, actual, actual), []);
});

test('damage hints skip capped hits fixed damage reordered events and indirect damage', () => {
    const sets = [{key: 'p2: Snorlax', set: {species: 'Snorlax', ivs: {atk: 31}, evs: {hp: 1}}}];
    const variables = [{key: 'p2: Snorlax', stat: 'atk'}];
    const before = {log: [], request: {side: {pokemon: [{ident: 'p1: Pikachu', condition: '100/100'}]}}};
    const expected = {log: ['|move|p2a: Snorlax|Tackle|p1a: Pikachu', '|-damage|p1a: Pikachu|80/100']};
    for (const move of ['Seismic Toss', 'Body Press', 'Foul Play']) {
        const a = {log: [expected.log[0].replace('Tackle', move), '|-damage|p1a: Pikachu|90/100']};
        const b = {log: [a.log[0], expected.log[1]]};
        assert.deepEqual(damageInvestmentHints(sets, variables, before, a, b), []);
    }
    const capped = {log: [expected.log[0], '|-damage|p1a: Pikachu|0 fnt']};
    assert.deepEqual(damageInvestmentHints(sets, variables, before, capped, expected), []);
    const reordered = {log: ['|move|p1a: Pikachu|Thunderbolt|p2a: Snorlax', '|-damage|p1a: Pikachu|90/100']};
    assert.deepEqual(damageInvestmentHints(sets, variables, before, reordered, expected), []);
    const indirect = {log: [expected.log[0], '|-damage|p1a: Pikachu|90/100|[from] Recoil']};
    assert.deepEqual(damageInvestmentHints(sets, variables, before, indirect, expected), []);
});

test('public opponent health guides bulk downward without changing unrelated stats or fixed health', () => {
    const sets = [{key: 'p2: Snorlax', set: {species: 'Snorlax', level: 100, nature: 'Careful',
        ivs: {hp: 31, spd: 31, atk: 31}, evs: {hp: 1}}}];
    const variables = ['hp', 'spd', 'atk'].map(stat => ({key: sets[0].key, stat}));
    const before = {log: ['|switch|p2a: Snorlax|Snorlax|100/100']};
    const prefix = [...before.log, '|move|p1a: Pikachu|Thunderbolt|p2a: Snorlax'];
    const actual = {log: [...prefix, '|-damage|p2a: Snorlax|90/100']};
    const expected = {log: [...prefix, '|-damage|p2a: Snorlax|80/100']};
    const hints = damageInvestmentHints(sets, variables, before, actual, expected);
    assert.deepEqual(hints.map(hint => hint.stat), ['hp', 'spd']);
    assert(hints.every(hint => hint.values.every(value => value >= 0 && value < 31)));
    assert.deepEqual(damageInvestmentHints(sets, variables, {log: []},
        {log: actual.log.slice(1)}, {log: expected.log.slice(1)}), []);
    const fixed = [{key: 'p2: Snorlax', set: {...sets[0].set, species: 'Shedinja'}}];
    assert.deepEqual(damageInvestmentHints(fixed, [variables[0]], before, actual, expected), []);
});

test('item conflict proposals preserve revealed items friendly state and unrelated build parameters', () => {
    const sets = [{key: 'p2: Clefable', set: {species: 'Clefable', item: 'Toxic Orb',
        ability: 'Cute Charm', nature: 'Bold', moves: ['moonblast'], evs: {hp: 252}}}];
    const facts = {opponent: {pokemon: [{key: 'p2: Clefable', item: null}]}};
    const before = {log: ['|turn|1']}, actual = {log: [...before.log,
        '|-status|p2a: Clefable|tox|[from] item: Toxic Orb']}, expected = {log: [...before.log, '|upkeep']};
    const original = structuredClone(sets);
    assert.deepEqual(itemConflictAlternatives(sets, facts, before, actual, expected),
        [[{...sets[0], set: {...sets[0].set, item: ''}}]]);
    assert.deepEqual(sets, original);
    const revealed = structuredClone(facts); revealed.opponent.pokemon[0].item = {current: 'toxicorb'};
    assert.deepEqual(itemConflictAlternatives(sets, revealed, before, actual, expected), []);
    assert.deepEqual(itemConflictAlternatives(sets, facts, before, expected, expected), []);
    const friendly = {log: [...before.log, '|-status|p1a: Clefable|tox|[from] item: Toxic Orb']};
    assert.deepEqual(itemConflictAlternatives(sets, facts, before, friendly, expected), []);
    const unrelated = {log: [...before.log, '|-status|p2a: Clefable|brn|[from] item: Flame Orb']};
    assert.deepEqual(itemConflictAlternatives(sets, facts, before, unrelated, expected), []);
});

test('redirect proposals preserve revealed abilities and ignore missing targets or unrelated events', () => {
    const battle = createHybridFixture();
    try {
        const before = playerObservation(battle, 'p2'), facts = observeBeliefs(before);
        const sets = battle.p1.pokemon.map(mon => ({key: mon.fullname, set: structuredClone(mon.set)}));
        const original = structuredClone(sets);
        const expected = {...before, log: [...before.log, '|move|p2a: Snorlax|Thunder Wave|p2b: Bronzong']};
        const actual = {...before, log: [...before.log, '|move|p2a: Snorlax|Thunder Wave|p1a: Pikachu']};
        const proposals = redirectAlternatives(sets, facts, before, actual, expected);
        assert(proposals.length > 0 && proposals.length <= 8);
        assert(proposals.some(proposal => proposal[0].set.ability === 'Lightning Rod'));
        assert.deepEqual(sets, original);
        const revealed = structuredClone(facts);
        revealed.opponent.pokemon.find(mon => mon.key === 'p1: Pikachu').ability = 'static';
        assert.deepEqual(redirectAlternatives(sets, revealed, before, actual, expected), []);
        assert.deepEqual(redirectAlternatives(sets, facts, before, expected, expected), []);
        const stopped = {...before, log: [...before.log, '|move|p2a: Snorlax|Thunder Wave||[still]']};
        assert.deepEqual(redirectAlternatives(sets, facts, before, actual, stopped), []);
    } finally { battle.destroy(); }
});

test('native damage roll enumeration includes a known legal hit without mutating its parent', async () => {
    const battle = createHybridFixture();
    try {
        const position = capturePosition(battle, 'fixture'), original = position.state_json;
        const expected = advancePosition(position, choices, {mode: 'sample', seed: SEED}).observations.p1;
        const result = await diagnoseRolls(position, choices, SEED, expected, budget(), loss);
        assert.equal(result.status, 'conditional_legal_roll_match');
        assert.equal(result.exhaustive, true); assert.equal(result.max_damage_events, 1);
        assert.equal(result.witness_eligible, false); assert.equal(position.state_json, original);
    } finally { battle.destroy(); }
});

test('an impossible private request is excluded only within the explicitly fixed event scope', async () => {
    const battle = createHybridFixture();
    try {
        const position = capturePosition(battle, 'fixture');
        const expected = advancePosition(position, choices, {mode: 'sample', seed: SEED}).observations.p1;
        expected.request.side.pokemon[0].condition = '999/999';
        const result = await diagnoseRolls(position, choices, SEED, expected, budget(), loss);
        assert.equal(result.status, 'no_roll_match_under_fixed_events');
        assert.equal(result.exhaustive, true); assert.equal(result.conditional, true);
        const limited = await diagnoseRolls(position, choices, SEED, expected,
            {available: () => false, consume() { throw new Error('budget exceeded'); }}, loss);
        assert.equal(limited.status, 'inconclusive'); assert.equal(limited.exhaustive, false);
    } finally { battle.destroy(); }
});

test('multiple damage events never turn a nonexhaustive search into an impossibility claim', async () => {
    const battle = createHybridFixture();
    try {
        const position = capturePosition(battle, 'fixture');
        const attacks = {p1: 'move 1 1, move 1 1', p2: 'move 3, move 3'};
        const expected = advancePosition(position, attacks, {mode: 'sample', seed: SEED}).observations.p1;
        expected.request.side.pokemon[0].condition = '999/999';
        const result = await diagnoseRolls(position, attacks, SEED, expected, budget(), loss);
        assert(result.max_damage_events > 1); assert.equal(result.exhaustive, false);
        assert.equal(result.status, 'inconclusive'); assert(result.trials <= 64);
    } finally { battle.destroy(); }
});

test('mechanical alternatives preserve revealed items abilities moves and original proposals', () => {
    const sets = [{key: 'p2: Snorlax', set: {species: 'Snorlax', ability: 'Immunity', item: '',
        nature: 'Serious', moves: ['tackle']}}];
    const facts = {opponent: {pokemon: [{key: sets[0].key, ability: 'immunity',
        item: {current: '', last_revealed: 'sitrusberry'}}]}};
    const variables = [{key: sets[0].key, stat: 'spe'}], original = structuredClone(sets);
    const proposals = mechanicalAlternatives(sets, facts, variables, true);
    assert(proposals.length); assert(proposals.every(p => p[0].set.ability === 'Immunity' && p[0].set.item === ''));
    assert(proposals.every(p => p[0].set.moves[0] === 'tackle')); assert.deepEqual(sets, original);
    facts.opponent.pokemon[0].ability = null; facts.opponent.pokemon[0].item = null;
    const unknown = mechanicalAlternatives(sets, facts, variables, true);
    assert(unknown.some(p => p[0].set.item === 'Choice Scarf'));
    assert(unknown.some(p => p[0].set.ability === 'Thick Fat'));
});

test('mechanics recovery still requires full natural replay and retains only sampled witness ranges', async () => {
    const battle = createHybridFixture();
    try {
        const before = playerObservation(battle, 'p1'), position = capturePosition(battle, 'fixture');
        const next = advancePosition(position, choices, {mode: 'sample', seed: SEED});
        const failure = {history: {observations: [before, next.observations.p1], own_choices: [choices.p1]},
            simulation_trace: {position, choices, expected: next.observations.p1, seed: SEED}};
        const original = structuredClone(failure);
        const report = await fitJointTransition(failure, null, {mechanics: true, max_nodes: 1, seeds: 1});
        assert(report.independently_verified); assert.equal(report.investment_constraints.status, 'sampled_exact_witnesses');
        assert.equal(report.investment_constraints.exhaustive, false);
        assert(report.investment_constraints.ranges.some(range => range.sampled_values.length));
        assert.deepEqual(failure, original);
        assert.equal(observeBeliefs(before).opponent.pokemon.length, 2);
        assert.deepEqual(investmentRanges([], [{key: 'p2: Unknown', stat: 'hp'}])[0].sampled_values, []);
    } finally { battle.destroy(); }
});

test('recoil uses the native chosen damage roll and remains a diagnostic not an accepted witness', () => {
    const battle = createHybridFixture({changeTeams: teams => { teams[0][0].moves[0] = 'wildcharge'; }});
    try {
        const position = capturePosition(battle, 'fixture');
        const low = rollReplay(position, choices, SEED, 'p1', [15]);
        const high = rollReplay(position, choices, SEED, 'p1', [0]);
        assert(low.observation.log.some(line => line.includes('[from] Recoil')));
        assert.notDeepEqual(low.observation, high.observation);
    } finally { battle.destroy(); }
});

test('mechanics recovery explains hidden offensive items without copying an actual hidden build', async () => {
    const actual = createHybridFixture({changeTeams: teams => { teams[1][0].item = 'Choice Band'; }});
    const hypothesis = createHybridFixture();
    try {
        const before = playerObservation(actual, 'p1'), position = capturePosition(hypothesis, 'fixture');
        assert.deepEqual(before, playerObservation(hypothesis, 'p1'));
        const attacks = {p1: 'move 3 -2, move 2', p2: 'move 1 1, move 3'};
        const next = advancePosition(capturePosition(actual, 'fixture'), attacks, {mode: 'sample', seed: SEED});
        const failure = {history: {observations: [before, next.observations.p1], own_choices: [attacks.p1]},
            simulation_trace: {position, choices: attacks, expected: next.observations.p1, seed: SEED}};
        const original = structuredClone(failure);
        const result = await fitJointTransition(failure, null, {mechanics: true, max_nodes: 192, seeds: 1});
        assert(result.validation_gate_passed, JSON.stringify({loss: result.best_loss, rolls: result.roll_diagnostics}));
        assert(result.mechanical_proposals > 0); assert.deepEqual(failure, original);
        assert(result.roll_diagnostics.length);
    } finally { actual.destroy(); hypothesis.destroy(); }
});

test('native speed recovery accounts for choice scarf without imposing a raw speed ordering', async () => {
    const make = item => createHybridFixture({changeTeams: teams => {
        Object.assign(teams[1][0], {species: 'Gallade', ability: 'Steadfast', item,
            moves: ['psychocut', 'protect', 'swordsdance', 'rest']});
    }});
    const actual = make('Choice Scarf'), hypothesis = make('');
    try {
        const before = playerObservation(actual, 'p1'), position = capturePosition(hypothesis, 'fixture');
        assert.deepEqual(before, playerObservation(hypothesis, 'p1'));
        const attacks = {p1: 'move 1 1, move 2', p2: 'move 1 1, move 3'};
        const next = advancePosition(capturePosition(actual, 'fixture'), attacks, {mode: 'sample', seed: SEED});
        const failure = {history: {observations: [before, next.observations.p1], own_choices: [attacks.p1]},
            simulation_trace: {position, choices: attacks, expected: next.observations.p1, seed: SEED}};
        const result = await fitJointTransition(failure, null, {mechanics: true, max_nodes: 192, seeds: 1});
        assert(result.validation_gate_passed, JSON.stringify({loss: result.best_loss, mismatch: result.best_mismatch}));
        assert(result.mechanical_proposals > 0);
    } finally { actual.destroy(); hypothesis.destroy(); }
});

test('multiple observed hits share one build and a forged earlier hit cannot be discarded', async () => {
    const battle = createHybridFixture();
    try {
        const before = playerObservation(battle, 'p1'), position = capturePosition(battle, 'fixture');
        const first = advancePosition(position, choices, {mode: 'sample', seed: SEED});
        const second = advancePosition(first.position, choices, {mode: 'sample', seed: SEED});
        const failure = {opening_position: position, replay_steps: [{choices, seed: SEED}],
            history: {observations: [before, first.observations.p1, second.observations.p1], own_choices: [choices.p1, choices.p1]},
            simulation_trace: {position: first.position, choices, seed: SEED, expected: second.observations.p1}};
        const result = await fitJointTransition(failure, null, {mechanics: true, max_nodes: 1, seeds: 1});
        assert(result.validation_gate_passed); assert.equal(result.witness.steps.length, 2);
        failure.history.observations[1].request.side.pokemon[0].condition = '999/999';
        const rejected = await fitJointTransition(failure, null, {mechanics: true, max_nodes: 64, seeds: 1});
        assert.equal(rejected.validation_gate_passed, false); assert.equal(rejected.witness, null);
    } finally { battle.destroy(); }
});
