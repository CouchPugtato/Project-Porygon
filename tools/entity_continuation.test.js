'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const os = require('node:os');
const {block, advance} = require('./entity_continuation');
const {native, digest, read} = require('./entity_trial');
const {pool} = require('./entity_teams');
const {hashFile} = require('./tactical_teacher_smoke');

test('stages use independent streams and separate checkpoint files', () => {
    const ctx = {file: name => name, id: 'test', milestones: [25000,50000,75000,100000], training: {seed_offset: 4000000}};
    const stages = [1,2,3].map(i => block(ctx, i));
    assert.deepEqual(stages.map(s => s.milestones), [[25000,50000],[50000,75000],[75000,100000]]);
    assert.equal(new Set(stages.map(s => s.file('46401.json'))).size, 3);
    assert.equal(new Set(stages.map(s => s.training.seed_offset)).size, 3);
});

test('interrupted stages preserve optimizer steps and frozen controls',
    {skip: process.env.PORYGON_ENTITY_INTEGRATION !== '1'}, async t => {
        const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'entity-stages-'));
        const file = name => path.join(dir, name);
        t.after(() => fs.rm(dir, {recursive: true, force: true}));
        const contract = digest('continuation test');
        const checkpoint = file('initial.bin');
        await native('init', 'entity', 17, checkpoint, contract);
        const sha256 = await hashFile(checkpoint);
        let calls = 0;
        const ctx = {id: contract, file, teams: pool(), milestones: [0,3,6],
            parents: [{seed: 17, decisions: 0, checkpoint, sha256, contract, updates: 0}],
            training: {seed_offset: 18000}, development: {random: 2, tactical: 2, seed: 71000},
            async check() {if (++calls === 6) throw new Error('pause');}};
        await assert.rejects(advance(ctx), /pause/);
        const first = (await read(file('3_17.json'))).state;
        assert.equal(first.consumed, 3);
        await advance(ctx);
        assert.equal((await read(file('3_report.json'))).state.models[0].sha256, first.sha256);
        await advance(ctx);
        const final = (await read(file('6_report.json'))).state.models[0];
        assert.equal(final.updates, 4);
        assert.equal(final.decisions, 6);
        assert.equal(await hashFile(checkpoint), sha256);
        assert.equal(await hashFile(first.snapshots.at(-1).checkpoint), first.sha256);
        assert.equal(await hashFile(final.checkpoint), final.sha256);
    });
