'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const {createHash} = require('node:crypto');
const {task, verify} = require('./entity_trial');
const {TeamValidator} = require('../external/pokemon-showdown/dist/sim/team-validator');
const {battleSeeds} = require('./tactical_teacher_smoke');

function signed(state) {
    return {state, checksum: createHash('sha256').update(JSON.stringify(state)).digest('hex')};
}

test('a stale or duplicated update cannot advance a trial cursor', () => {
    const row = {game: {index: 0}, update: {accepted: 7, consumed: 7, updates: 2}};
    const state = {contract: 'trial', consumed: 7, training: [row]};
    const saved = signed(state);
    assert.equal(verify(saved, 'trial').consumed, 7);
    assert.throws(() => verify(saved, 'other'), /incompatible/);
    state.consumed++;
    assert.throws(() => verify(saved, 'trial'), /incompatible/);
    assert.throws(() => verify(signed(state), 'trial'), /decision count/);
    state.training.push(row);
    assert.throws(() => verify(signed(state), 'trial'), /training cursor/);
});

test('controlled teams have disjoint species and legal sets', () => {
    const validator = new TeamValidator('gen9doublesou');
    for (const team of task.teams) assert.equal(validator.validateTeam(structuredClone(team)), null);
    const species = pairs => new Set(pairs.flat().flatMap(i => task.teams[i].map(member => member.species)));
    const training = species(task.training);
    for (const name of species(task.evaluation)) assert.equal(training.has(name), false);
});

test('matched side swaps preserve the actor and opponent streams', () => {
    for (let i = 0; i < 8; i += 2) {
        const left = battleSeeds(66401, i, true);
        const right = battleSeeds(66401, i + 1, true);
        assert.deepEqual(left.inference, right.inference.reverse());
        assert.equal(left.battle, right.battle);
        assert.equal(left.random, right.random);
        assert.notEqual(left.battle, battleSeeds(56401, i, true).battle);
    }
});

test('interrupted collection and stale update files replay exactly once',
    {skip: process.env.PORYGON_ENTITY_INTEGRATION !== '1'}, async t => {
        const fs = require('node:fs/promises');
        const path = require('node:path');
        const os = require('node:os');
        const {cycle, identity} = require('./entity_trial');
        const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'entity-recovery-'));
        t.after(() => fs.rm(dir, {recursive: true, force: true}));
        const plan = {identity: await identity(), opponents: ['random'], eval_seeds: [91035],
            eval_games: 2, decisions: 6, milestones: [3]};
        const manifest = path.join(dir, 'entity_17.json');
        const invoke = deadline => cycle(dir, plan, 'entity', 17, deadline);
        await assert.rejects(invoke(0), /budget/);
        const initial = await fs.readFile(manifest);
        const first = await invoke(Date.now() + 300000);
        assert.equal(first.consumed, 6);
        assert.equal(first.training.length, 2);
        assert.equal(first.at_3.length, 2);
        assert.equal(first.snapshots[0].decisions, 3);
        const {spawnSync} = require('node:child_process');
        const exe = path.resolve('build-local/entity', process.platform === 'win32' ? 'entity_trial.exe' : 'entity_trial');
        const record = JSON.parse(await fs.readFile(path.join(dir, 'entity_17_0.seq.json'), 'utf8'));
        const bad = path.join(dir, 'rejected.seq');
        const rejected = structuredClone(record.trace);
        rejected.find(row => row.type === 'decision_accepted').type = 'decision_rejected';
        const result = spawnSync(exe, ['agent', JSON.parse(initial).state.checkpoint,
            String(record.game.seeds.inference[0]), bad, first.contract], {
            windowsHide: true, timeout: 10000, encoding: 'utf8',
            input: rejected.map(row => JSON.stringify(row)).join('\n') + '\n',
        });
        assert.equal(result.status, 1);
        assert.match(result.stderr, /invalid trial transition at decision 0/);
        await assert.rejects(fs.access(bad), {code: 'ENOENT'});
        // simulate loss of the manifest publication after a complete native update
        await fs.writeFile(manifest, initial);
        const restored = await invoke(Date.now() + 300000);
        assert.equal(restored.sha256, first.sha256);
        assert.equal(restored.training[0].sequence_sha256, first.training[0].sequence_sha256);
        assert.equal(restored.training[0].update.updates, 2);
        assert.deepEqual(await invoke(0), restored);
        await fs.appendFile(restored.checkpoint, 'bad');
        await assert.rejects(invoke(0), /checkpoint changed/);
    });

test('partner damage counts exclude support moves and self targeting', () => {
    const {targetingStats} = require('./entity_trial');
    const trace = [
        {type: 'request', payload: {active: [
            {moves: [{id: 'thunderbolt'}, {id: 'helpinghand'}]}, {moves: [{id: 'surf'}]}]}},
        {type: 'decision_accepted', command: '/choose move 1 -2, move 1 -1'},
        {type: 'decision_accepted', command: '/choose move 2 -2, move 1 1'},
        {type: 'decision_accepted', command: '/choose move 1 -1, move 1 2'},
    ];
    assert.deepEqual(targetingStats(trace, 3),
        {explicitly_targeted_damaging_moves: 5, damaging_partner_targets: 2});
    assert.deepEqual(targetingStats(trace, 1),
        {explicitly_targeted_damaging_moves: 2, damaging_partner_targets: 2});
});

test('changing unrevealed reserves and move order leaves the player view unchanged', () => {
    const {Battle} = require('../external/pokemon-showdown/dist/sim');
    const {extractChannelMessages} = require('../external/pokemon-showdown/dist/sim/battle');
    const opening = team => {
        const battle = new Battle({formatid: task.format, seed: [9, 8, 7, 6],
            p1: {name: 'Actor', team: structuredClone(task.teams[0])}, p2: {name: 'Enemy', team}});
        try {
            return {request: structuredClone(battle.p1.activeRequest),
                events: extractChannelMessages(battle.log.join('\n'), [1])[1].filter(line => !line.startsWith('|t:|'))};
        } finally { battle.destroy(); }
    };
    const enemy = structuredClone(task.teams[1]);
    const before = opening(structuredClone(enemy));
    enemy[0].moves.reverse();
    enemy[2] = structuredClone(task.teams[3][2]);
    assert.ok(before.request.active.length);
    assert.deepEqual(opening(enemy), before);
});
