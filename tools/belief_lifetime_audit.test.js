'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const {assessLifetime, gameHash, auditGame} = require('./belief_lifetime_audit');

test('delayed capped drain evidence recovers an exact hp ambiguity from six turns earlier', async () => {
    const game = await auditGame(28, {seed: 38301, max_boundaries: 20, mode: 'known-build',
        repair_ms: 8000, repair_nodes: 8192, max_game_seconds: 30});
    const control = game.models.known_build_control;
    assert.equal(game.status, 'boundary_limit');
    assert.equal(control.boundaries, 20); assert.equal(control.verified, 20);
    assert.equal(control.first_failure, null);
    assert.equal(game.models.observation_only.evaluated, false);
    assert.equal(control.complete_history_verified, false);
});

test('observation only recovery repairs revealed queued commands without the fixture opening', async () => {
    const game = await auditGame(0, {seed: 38301, max_boundaries: 2, mode: 'both', observation_recovery: true,
        repair_ms: 100, repair_nodes: 128, max_game_seconds: 30});
    const model = game.models.observation_only;
    assert.equal(model.verified, 2); assert.equal(model.first_failure, null);
    assert(model.recovery_successes >= 1);
    assert(model.recovery_results.some(result => result.verified && result.stage === 'move_completion'));
    assert.equal(model.complete_history_verified, false);
});

test('lifetime readiness requires both a perfect known build control and sustained observation only coverage', () => {
    const make = () => ({status: 'completed', models: {
        known_build_control: {boundaries: 20, verified: 20, complete_history_verified: true},
        observation_only: {boundaries: 20, verified: 20, complete_history_verified: true}}});
    const games = Array.from({length: 20}, make);
    assert(assessLifetime(games).capability_satisfied);
    assert.equal(assessLifetime(games.slice(0, 2)).capability_satisfied, false);
    games[0].models.known_build_control.complete_history_verified = false;
    assert.equal(assessLifetime(games).capability_satisfied, false);
    games[0] = make();
    for (const game of games.slice(0, 5)) game.models.observation_only.complete_history_verified = false;
    assert.equal(assessLifetime(games).capability_satisfied, false);
});

test('audit record hashes bind retained failures and model coverage for crash resume', () => {
    const game = {index: 0, status: 'completed', models: {known_build_control: {verified: 10}}};
    game.record_hash = gameHash(game);
    assert.equal(gameHash(game), game.record_hash);
    game.models.known_build_control.verified = 11;
    assert.notEqual(gameHash(game), game.record_hash);
});

test('a successful privileged control only audit cannot satisfy observation only capability readiness', () => {
    const games = Array.from({length: 20}, () => ({status: 'completed', models: {
        known_build_control: {boundaries: 20, verified: 20, complete_history_verified: true, evaluated: true},
        observation_only: {boundaries: 0, verified: 0, complete_history_verified: false, evaluated: false}}}));
    const result = assessLifetime(games);
    assert(result.known_build_control_ready); assert.equal(result.capability_satisfied, false);
    assert.equal(result.models.observation_only.evaluated_games, 0);
});
