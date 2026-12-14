'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const {createHash} = require('node:crypto');
const {decisionCases} = require('./fixtures/decision_quality');
const {createHybridFixture} = require('./fixtures/hybrid_cycle');
const {capturePosition, playerObservation} = require('./position_simulator');
const {publicSearch, fixedSearch, scoreCommand, evaluateCase, summarizeDecisions, assessDecisions,
    validateDecisionConfig, validateProgress} = require('./decision_benchmark');
const {validateBenchmark, schedule, candidateIdentity, baselineIdentity} = require('./hybrid_benchmark');
const {HybridAgent} = require('./hybrid_agent');
const {advancePosition} = require('./position_simulator');
const CONFIG = require('../config/experimental/decision_benchmark.json');
const SEED = [431, 1, 2, 3];

test('decision provenance pins the actual candidate without requiring an unused opponent', async () => {
    const hashes = [], config = {checkpoint: 'missing-parent.chk', candidate_checkpoint: 'candidate.chk'};
    const hash = async filename => {
        hashes.push(filename);
        if (filename.endsWith('missing-parent.chk')) throw new Error('missing parent');
        return filename;
    };
    const identity = await candidateIdentity(config, hash);
    assert.equal(hashes.length, 2);
    assert(identity.candidate_checkpoint.endsWith('candidate.chk'));
    assert(!Object.hasOwn(identity, 'checkpoint'));
    await assert.rejects(baselineIdentity(config, hash), /missing parent/);
    assert.equal((await baselineIdentity({...config, opponents: ['random', 'confirmed']}, hash)).checkpoint, null);
    await assert.rejects(candidateIdentity({checkpoint: 'missing-parent.chk'}, hash), /missing parent/);
});

test('learned action bundles stay separate from hybrid search profiles and require exact pins', () => {
    const config = structuredClone(require('../config/experimental/hybrid_decision_pilot.json'));
    config.profiles[1] = {name: 'updated', baseline: false, bundle: {path: 'pilot.json', sha256: 'a'.repeat(64)}};
    validateBenchmark(config);
    assert.throws(() => validateBenchmark({...config, profiles: [{...config.profiles[1], search: {}}]}), /separate from search/);
    assert.throws(() => validateBenchmark({...config, profiles: [{...config.profiles[1], bundle: {path: 'pilot.json', sha256: ''}}]}), /pinned/);
});

test('decision cases freeze six tactical families in separate development and evaluation variants', () => {
    const cases = decisionCases();
    assert.equal(cases.length, 12); assert.equal(new Set(cases.map(entry => entry.id)).size, 12);
    for (const split of ['development', 'evaluation']) {
        const subset = cases.filter(entry => entry.split === split);
        assert.equal(new Set(subset.map(entry => entry.skill)).size, 6);
        for (const entry of subset) { const battle = entry.create(); battle.destroy(); }
    }
    validateDecisionConfig(CONFIG);
    assert.throws(() => validateDecisionConfig({...CONFIG, evaluation_samples: Infinity}), /bounded/);
});

test('native heldout rollouts distinguish targeting and defensive tera under declared responses', async () => {
    for (const entry of decisionCases().filter(entry => entry.split === 'evaluation' && ['targeting', 'tera'].includes(entry.skill))) {
        const battle = entry.create();
        try {
            const position = capturePosition(battle, 'fixture'), original = position.state_json;
            const reference = await scoreCommand(position, 'p1', entry.reference, [entry.response], 2, 44001);
            const preferred = await scoreCommand(position, 'p1', entry.preferred, [entry.response], 2, 44001);
            assert(reference.complete && preferred.complete); assert(preferred.mean > reference.mean, entry.id);
            assert.equal(position.state_json, original); assert(preferred.nodes <= 14);
        } finally { battle.destroy(); }
    }
});

test('observation search is unchanged when hidden fixture truth changes behind the same view', async () => {
    const first = createHybridFixture(), second = createHybridFixture({changeTeams: teams => { teams[1][0].evs.hp = 128; }});
    try {
        const view = playerObservation(first, 'p1'); assert.deepEqual(view, playerObservation(second, 'p1'));
        const settings = {seed: SEED, beliefs: {particles: 1, max_nodes: 32, max_elapsed_ms: 5000},
            search: {...CONFIG.search, seed: SEED, candidates: 2, responses: 1, max_nodes: 32}};
        const a = await publicSearch(view, 'move 4, move 2', settings);
        const b = await publicSearch(playerObservation(second, 'p1'), 'move 4, move 2', settings);
        assert.equal(a.search?.selected_command, b.search?.selected_command);
        assert.deepEqual(a.search?.candidates, b.search?.candidates);
        assert.equal(a.belief.supported, b.belief.supported);
    } finally { first.destroy(); second.destroy(); }
});

test('supplied candidate diagnostics reject illegal choices and never reinterpret them as automatic coverage', async () => {
    const battle = createHybridFixture();
    try {
        const view = playerObservation(battle, 'p1'), position = capturePosition(battle, 'fixture');
        const search = {...CONFIG.search, seed: SEED, candidates: 2, responses: 1, max_nodes: 32};
        const result = await fixedSearch(view, [position], 'move 4, move 2', search, null, ['move 4, move 2']);
        assert.equal(result.candidate_source, 'supplied_diagnostic_pool');
        assert.equal(result.response_commands.length, 1); assert.equal(result.response_commands[0].length, 1);
        await assert.rejects(() => fixedSearch(view, [position], 'move 4, move 2', search, null, ['switch 99']), /legal observation/);
    } finally { battle.destroy(); }
});

test('the full decision comparison exposes only player views to its reference and keeps shadow actions unchanged', async () => {
    const entry = decisionCases()[0];
    const config = {...CONFIG, search: {...CONFIG.search, candidates: 2, responses: 1, max_nodes: 32},
        beliefs: {...CONFIG.beliefs, particles: 1, max_nodes: 32}, evaluation_samples: 2, evaluation_responses: 1};
    const record = await evaluateCase(entry, config, null, async view => {
        assert.equal(view.side, 'p1'); assert.equal(view.position, undefined); assert.equal(view.worlds, undefined);
        return entry.reference;
    });
    assert.equal(record.known.information_mode, 'privileged_fixture_control');
    assert.equal(record.controlled_pair.candidate_generation_under_test, false);
    assert.equal(record.shadow.intervention, false); assert.equal(record.shadow.selected_command, entry.reference);
    assert.equal(record.training_eligible, false); assert.equal(record.strength_claim, false);
    assert.equal(summarizeDecisions([record]).development.cases, 1);
});

test('battle profiles separate baseline shadow and explicitly enabled selective play under bounded resources', () => {
    for (const name of ['hybrid_decision_shadow', 'hybrid_decision_pilot']) {
        const config = require(`../config/experimental/${name}.json`);
        validateBenchmark(config); assert(config.profiles.some(profile => profile.baseline));
        assert.deepEqual(config.opponents, ['random', 'confirmed', 'tactical']);
        assert.equal(config.profiles[1].intervention.allow_override, name.endsWith('pilot'));
        assert.equal(schedule(config).length, 24);
    }
});

test('a known state decision regression directs investigation toward search without authorizing a larger run', () => {
    const record = {reference: 'baseline', known: {search: {selected_command: 'bad'}},
        observation_only: {search: null}, heldout: {baseline: {complete: true, mean: 0}, bad: {complete: true, mean: -1}}};
    const assessment = assessDecisions([record]);
    assert.equal(assessment.known_compared, 1); assert.equal(assessment.observed_compared, 0);
    assert.equal(assessment.known_worse, 1);
    assert.equal(assessment.next_investigation, 'opponent_response_coverage_and_leaf_evaluation');
    assert.equal(assessment.larger_strength_run_justified, false); assert.equal(assessment.promotion_authorized, false);
});

test('decision resume pins sources baseline split schedule and completed record integrity', () => {
    const expected = {identity: {source: 'a'}, config: {seed: 1}, baseline: {checkpoint: 'same'}, referenceMode: 'native'};
    const manifest = [{id: 'development_a'}, {id: 'evaluation_a'}];
    const body = {id: 'development_a', shadow: {intervention: false}};
    const record = {...body, record_hash: createHash('sha256').update(JSON.stringify(body)).digest('hex')};
    const saved = {...expected, manifest, records: [record]};
    assert.deepEqual(validateProgress(saved, expected, manifest), [record]);
    assert.throws(() => validateProgress(saved, {...expected, identity: {source: 'b'}}, manifest), /identity/);
    assert.throws(() => validateProgress(saved, {...expected, baseline: {checkpoint: 'new'}}, manifest), /identity/);
    assert.throws(() => validateProgress(saved, expected, [...manifest].reverse()), /identity/);
    const corrupt = structuredClone(saved); corrupt.records[0].shadow.intervention = true;
    assert.throws(() => validateProgress(corrupt, expected, manifest), /corrupted/);
});

test('the live bridge can apply a verified fixture recommendation and shadow mode keeps the original action', async () => {
    const controlled = variant => createHybridFixture({changeTeams: teams => {
        // isolate the bridge recommendation from enemy attack ordering
        teams[1][0].moves = ['amnesia']; teams[1][1].moves = ['irondefense'];
        if (variant) teams[1][0].evs = {hp: 124, spd: 124};
    }});
    const first = controlled(false), second = controlled(true);
    try {
        const view = playerObservation(first, 'p1'), positions = [first, second].map(battle => capturePosition(battle, 'fixture'));
        const harmful = 'move 1 -2, move 2';
        for (const allow of [true, false]) {
            const baseline = {send() {}, nextMessage: async () => ({command: harmful, action: 0, action2: 0})};
            const wrapper = new HybridAgent(baseline, {seed: [371, 1, 2, 3],
                beliefs: {particles: 2}, search: {candidates: 4, responses: 1, chance_samples: 2,
                    continuation_choices: 1, max_nodes: 64, max_elapsed_ms: 3000}, intervention: {allow_override: allow}});
            for (const line of view.log) wrapper.send({type: 'event', line});
            await wrapper.observeRequest(view.request);
            // supplied complete worlds restricted to this explicitly labelled fixture control
            wrapper.planner.beliefs.history = {observations: [structuredClone(view)], own_choices: []};
            wrapper.planner.beliefs.worlds = positions;
            wrapper.planner.beliefs.paths = new Map(positions.map(position => [position.state_json, {opening: position, steps: []}]));
            wrapper.planner.beliefs.last = {supported: true, nodes: 0, elapsed_seconds: 0, rejections: {}};
            const action = await wrapper.nextMessage('action');
            assert.equal(wrapper.planner.stats.interventions, allow ? 1 : 0);
            assert.equal(action.training_eligible, false);
            if (allow) { assert.notEqual(action.command, harmful); assert.equal(action.action, -1); }
            else { assert.equal(action.command, harmful); assert.equal(wrapper.planner.stats.shadow_recommendations, 1); }
            const next = advancePosition(positions[0], {p1: action.command, p2: 'move 1, move 1'}, {mode: 'sample', seed: SEED});
            assert(next.turn > view.turn || next.phase === 'switch');
        }
    } finally { first.destroy(); second.destroy(); }
});
