'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const {parallel, resources, profile} = require('./scheduler');
const gate = {waitForCapacity: async () => {}};
const limits = {gate, slots: [], available: async () => true};
const deadline = () => Date.now() + 5000;

test('bounded jobs keep input order and never share an active device', async () => {
    const active = new Set();
    let peak = 0;
    const rows = await parallel([150,5,10,5], 3, {...limits, slots: ['a','b']}, deadline(), async (ms, {uuid}) => {
        assert.ok(!active.has(uuid));
        active.add(uuid);
        peak = Math.max(peak, active.size);
        await new Promise(done => setTimeout(done, ms));
        active.delete(uuid);
        return ms;
    });
    assert.equal(peak, 2);
    assert.deepEqual(rows, [150,5,10,5]);
});

test('failure prevents queued work and expired work never starts', async () => {
    let called = 0;
    const fail = async () => {called++; throw Error('failed');};
    await assert.rejects(parallel([1,2], 1, limits, deadline(), fail), /failed/);
    await assert.rejects(parallel([1], 1, limits, 0, fail), /deadline/);
    assert.equal(called, 1);
});

test('busy devices and duplicate assignments are rejected', async () => {
    const options = {gpus: [1], cpuPercent: 65, memoryPercent: 65, gpuPercent: 65};
    const readings = async () => [{index: 1, uuid: 'GPU-abc', load: 80, free: 4000, total: 8000}];
    const guard = await resources(options, readings);
    assert.equal(await guard.available(guard.slots[0]), false);
    assert.ok(guard.pauses.has('GPU-abc'));
    await assert.rejects(resources({...options, gpus: [1,1]}, readings));
    assert.equal(profile([{decisions: 15}, {decisions: 5}], 2).decisions_per_second, 10);
});
