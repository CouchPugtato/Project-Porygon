'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const {itemFixture, observationFixture, outcomeIdentity, fixedWorkFit} = require('./planner_fit_diagnostic');

test('outcome comparisons ignore native display time while retaining hidden health and chosen history', () => {
    const position = {state_json: JSON.stringify({log: ['|t:|1'], hp: 100})};
    const report = {witnesses: [{opening: position, position, steps: [{choices: {p1: 'move 1'}}]}]};
    const later = structuredClone(report);
    later.witnesses[0].opening.state_json = JSON.stringify({log: ['|t:|99'], hp: 100});
    assert.equal(outcomeIdentity(report), outcomeIdentity(later));
    later.witnesses[0].position.state_json = JSON.stringify({log: ['|t:|99'], hp: 99});
    assert.notEqual(outcomeIdentity(report), outcomeIdentity(later));
    const changed = structuredClone(report); changed.witnesses[0].steps[0].choices.p1 = 'move 2';
    assert.notEqual(outcomeIdentity(report), outcomeIdentity(changed));
});

test('fixed work fits repeat despite different waiting times without changing frozen inputs', async () => {
    const {failure} = itemFixture('Toxic Orb'), original = structuredClone(failure);
    const first = await fixedWorkFit(failure);
    let waits = 0;
    const second = await fixedWorkFit(failure, {}, {waitForCapacity: async () => {
        ++waits; await new Promise(resolve => setTimeout(resolve, 3));
    }});
    assert.equal(first.status, 'completed'); assert.equal(second.status, 'completed');
    assert.equal(first.outcome_sha256, second.outcome_sha256); assert(waits > 0);
    assert.equal(first.input_sha256, second.input_sha256); assert.deepEqual(failure, original);
});

test('causal item proposals solve native orb contradictions inside the same replay ceiling', async () => {
    for (const item of ['Toxic Orb', 'Flame Orb']) {
        const {failure} = itemFixture(item);
        const baseline = await fixedWorkFit(failure, {nativeReplays: 16});
        const targeted = await fixedWorkFit(failure, {nativeReplays: 16, causalItems: true});
        assert.equal(baseline.verified, false); assert.equal(targeted.verified, true);
        assert(targeted.item_proposals > 0); assert(targeted.native_replays < baseline.native_replays);
        assert(targeted.native_replays <= 16 && baseline.native_replays <= 16);
        const corrupt = structuredClone(failure);
        corrupt.history.observations.at(-1).request.side.pokemon[0].condition = '999/999';
        const rejected = await fixedWorkFit(corrupt, {nativeReplays: 16, causalItems: true});
        assert.equal(rejected.verified, false);
    }
});

test('a watchdog stop is inconclusive rather than a scored failure or a published witness', async () => {
    let time = 0;
    const result = await fixedWorkFit(itemFixture('Toxic Orb').failure,
        {safetyMilliseconds: 1}, null, () => time += 2);
    assert.equal(result.status, 'inconclusive_safety_stop'); assert.equal(result.verified, false);
    assert.equal(result.native_replays, 0);
    await assert.rejects(() => fixedWorkFit({}, {nativeReplays: 0}), /bounded fixed work/);
});

test('frozen observation cases expose player choices without fixture opponent commands', async () => {
    const entry = observationFixture(17, 1), {failure} = entry;
    const side = failure.history.observations[0].side;
    assert.deepEqual(Object.keys(failure.simulation_trace.choices), [side]);
    assert.equal(failure.replay_steps, undefined);
    const first = await fixedWorkFit(failure, {nativeReplays: 32});
    const second = await fixedWorkFit(failure, {nativeReplays: 32});
    assert.equal(first.status, 'completed'); assert.equal(first.outcome_sha256, second.outcome_sha256);
    assert(first.native_replays <= 32); assert.equal(first.verified, false);
});

test('damage guided proposals verify a mixed hidden build case inside an identical replay ceiling', async () => {
    const {failure} = observationFixture(17, 1), original = structuredClone(failure);
    const settings = {nativeReplays: 1024, causalItems: true};
    const baseline = await fixedWorkFit(failure, settings);
    const guided = await fixedWorkFit(failure, {...settings, guidedDamage: true});
    assert.equal(baseline.status, 'completed'); assert.equal(guided.status, 'completed');
    assert.equal(baseline.verified, false); assert.equal(guided.verified, true);
    assert(guided.damage_proposals > 0); assert(guided.native_replays <= settings.nativeReplays);
    const repeated = await fixedWorkFit(failure, {...settings, guidedDamage: true});
    assert.equal(guided.outcome_sha256, repeated.outcome_sha256);
    const corrupt = structuredClone(failure);
    corrupt.history.observations.at(-1).request.side.pokemon[0].condition = '999/999';
    const rejected = await fixedWorkFit(corrupt, {...settings, nativeReplays: 128, guidedDamage: true});
    assert.equal(rejected.verified, false); assert.deepEqual(failure, original);
});
