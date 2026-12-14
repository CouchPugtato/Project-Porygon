'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const {createHash} = require('node:crypto');
const {validateCycle, validateCycleResume} = require('./policy_learning_cycle');
const digest = value => createHash('sha256').update(JSON.stringify(value)).digest('hex');

test('fresh batch cycle refuses unbounded runtime and preserves the narrow learner objective', () => {
    const config = {run_name: 'run_0452_test', manifest: 'bundle.json', manifest_sha256: 'a'.repeat(64),
        rounds: 16, seed: 45201, learning_rate: .00002, max_seconds: 3600, objective: 'ppo_frozen_value_v1'};
    validateCycle(config);
    validateCycle({...config, rounds: 48, learner_variant: 'extended_batch_v1'});
    for (const change of [{rounds: 100}, {max_seconds: 7200}, {objective: 'ordinary_ppo'}, {learning_rate: .1}])
        assert.throws(() => validateCycle({...config, ...change}), /bounded/);
});

test('cycle resume rejects altered models settings and duplicated committed rounds', async t => {
    const folder = await fs.mkdtemp(path.join(os.tmpdir(), 'porygon-cycle-test-'));
    const actor = path.join(folder, 'actor.chk');
    t.after(async () => { await fs.rm(actor, {force: true}); await fs.rmdir(folder); });
    await fs.writeFile(actor, 'weights');
    const identity = {config: {rounds: 2}, sources: {cycle: 'source'}};
    const body = {index: 0, actor, actor_sha256: createHash('sha256').update('weights').digest('hex')};
    const round = {...body, record_sha256: digest(body)};
    const saved = {identity, rounds: [round], elapsed_seconds: 1};
    assert.deepEqual(await validateCycleResume(saved, identity), saved);
    await assert.rejects(validateCycleResume(saved, {...identity, config: {rounds: 3}}), /identity/);
    await assert.rejects(validateCycleResume({...saved, rounds: [round, round]}, identity), /round changed/);
    await fs.writeFile(actor, 'different weights');
    await assert.rejects(validateCycleResume(saved, identity), /round changed/);
});
