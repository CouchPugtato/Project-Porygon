'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const os = require('node:os');
const {read, battle, native, digest} = require('../tools/entity_trial');
const {hashFile} = require('../tools/tactical_teacher_smoke');
const {Resident} = require('./resident');
const {resources} = require('./scheduler');
const {train} = require('./run');
const enabled = process.env.PORYGON_ENTITY_INTEGRATION === '1';
const gpu = process.env.PORYGON_TEST_GPU;
const seed = 61471111;

async function fixture(t) {
    const dir = await fs.mkdtemp(path.join(os.tmpdir(),'resident-check-'));
    t.after(() => fs.rm(dir, {recursive: true, force: true}));
    const file = name => path.join(dir,name);
    const config = await read(path.join(__dirname,'trial.json'));
    const {teams,parents} = await read(config.source);
    return {file, teams, model: parents[0], config};
}

async function update(f, count, mode, device) {
    const worker = new Resident(f.model, count, mode, device);
    try {
        await worker.receive(-1, 'ready');
        const games = await Promise.all(Array.from({length: count}, (_,i) =>
            worker.game(i,f.teams,'training',seed,i,'random')));
        const result = await worker.receive(-1,'update','update ' + count + ' 32');
        const output = f.file(mode + count + '.bin');
        await worker.receive(-1,'saved','save ' + output);
        return {games,result,output};
    } finally { await worker.close(); }
}

test('single trajectory matches original decisions weights and optimizer state', {skip: !enabled}, async t => {
    const f = await fixture(t);
    const {model, teams, file} = f;
    const seq = file('serial.seq');
    const {game} = await battle(model.checkpoint, model.contract, seq, seed, 0, true, 'random', {teams,pair:[0,1]});
    const expected = await native('update', model.checkpoint, seq, file('serial.bin'), 32);
    const actual = await update(f,1,'cpu');
    assert.equal(actual.games[0].decisions, game.decisions);
    assert.deepEqual(actual.games[0].result, game.result);
    assert.equal(actual.result.consumed, expected.consumed);
    assert.equal(await hashFile(actual.output), await hashFile(file('serial.bin')));
});

test('two concurrent trajectories replay identically after interrupted publication', {skip: !enabled}, async t => {
    const f = await fixture(t);
    const config = {...f.config, batch: 2, snapshotBatches: 1, decisions: 80, trainingSeed: seed, tacticalPercent: 0};
    const plan = {...f, config, id: digest(config)};
    let calls = 0;
    const lane = {index: 0, wait: 0, check: async () => 0};
    await assert.rejects(train(plan, f.model, {...lane, check: async () => {
        if (++calls === 2) throw Error('pause');
        return 0;
    }}), /pause/);
    const resumed = await train(plan, f.model, lane);
    const uninterrupted = await train({...plan,file: name => f.file('clean_' + name)}, f.model, lane);
    assert.equal(resumed.model.sha256, uninterrupted.model.sha256);
    assert.equal(resumed.model.decisions, f.model.decisions + 80);
    assert.equal(await hashFile(f.model.checkpoint), f.model.sha256);
});

test('cuda and mixed decoder gradients track the full precision reference', {skip: !enabled || !gpu}, async t => {
    const f = await fixture(t);
    const guard = await resources({...f.config, gpus: [Number(gpu)]});
    const device = guard.slots[0];
    const reference = await update(f,2,'cpu');
    const bytes = await fs.readFile(reference.output);
    for (const mode of ['cuda','mixed']) {
        assert.ok(await guard.available(device), 'device busy');
        const actual = await update(f,2,mode,device);
        const data = await fs.readFile(actual.output);
        assert.equal(data.length, bytes.length);
        assert.equal(actual.result.consumed, reference.result.consumed);
        assert.equal(actual.result.updates, reference.result.updates);
        assert.ok(actual.result.gpu > 0);
        const size = Number(bytes.readBigUInt64LE(48));
        assert.ok(size > 0 && size * 3 < bytes.length);
        const max = [0,0,0];
        for (let offset = 0; offset < size * 3; offset += 4) {
            const i = bytes.length - size * 3 + offset;
            const group = Math.floor(offset / size);
            max[group] = Math.max(max[group], Math.abs(bytes.readFloatLE(i) - data.readFloatLE(i)));
        }
        console.log(mode, 'maximum parameter and moment errors', max, 'device seconds', actual.result.gpu);
        assert.ok(max.every(d => Number.isFinite(d) && d <= (mode === 'mixed' ? 1e-5 : 1e-6)));
        assert.ok(Math.abs(reference.result.kl - actual.result.kl) < 1e-6);
    }
});
