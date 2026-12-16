'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const os = require('node:os');
const {expand} = require('./rosters');
const {pair, schedule, select, advance} = require('./campaign');
const {choose, checkpoints, source} = require('./learning_check');
const {digest, read} = require('../tools/entity_trial');
const {resources} = require('./scheduler');
const {hashFile} = require('../tools/tactical_teacher_smoke');
const config = require('./campaign.json');
const integration = process.env.PORYGON_ENTITY_INTEGRATION === '1';

test('batch decision requires a positive margin on both opponents and stable parent scores', () => {
    const row = {interval:{low:-0.049},trained_vs_parent:{gain:0}};
    assert.equal(choose({random:row,tactical:row},0.05),2);
    for (const bad of [{interval:null},{interval:{low:-0.05}},{trained_vs_parent:{gain:-0.07}}])
        assert.equal(choose({random:row,tactical:{...row,...bad}},0.05),1);
});

test('each side pair keeps the same opponent and every stage covers all roster pairs', () => {
    const seen = new Set();
    for (let i = 0; i < 64*63*2; i += 2) {
        assert.deepEqual(pair(i),pair(i+1));
        assert.notEqual(...pair(i));
        seen.add(pair(i).join());
    }
    assert.equal(seen.size,64*63);
    for (const mix of config.opponents) {
        const next = schedule(mix,[{seed:1},{seed:2}],1234);
        const counts = {historical:0,tactical:0,random:0};
        for (let index = 0; index < 100; index += 2) {
            const game = next(index,0);
            assert.deepEqual(game,next(index+1,0));
            assert.equal(!!game.model,game.opponent === 'historical');
            counts[game.opponent] += 2;
        }
        assert.equal(counts.historical,mix.historical);
        assert.equal(counts.tactical,mix.tactical);
    }
});

test('earlier milestone wins equal development scores', () => {
    const row = wins => ({after:{wins,draws:0,games:10}});
    const a = {development:{random:row(6),tactical:row(4)}};
    const b = {development:{random:row(7),tactical:row(3)}};
    assert.equal(select([a,b]),a);
});

test('pool separates species and rotates legal held items', {skip:!integration}, async () => {
    const original = await read(source('plan.json'));
    const pool = expand(original,5);
    assert.equal(pool.stages.flat().length,320);
    const members = pool.stages.flat(2);
    assert.equal(new Set(members.map(p => p.species)).size,96);
    assert.equal(new Set(members.map(p => p.item)).size,12);
    const held = new Set(pool.evaluation.slice(24).flat().map(p => p.species));
    assert.equal(held.size,24);
    assert.ok(!members.some(p => held.has(p.species)));
});

test('campaign advances and resumes with frozen opponents and separate controls', {skip:!integration}, async t => {
    const dir = await fs.mkdtemp(path.join(os.tmpdir(),'campaign-'));
    t.after(() => fs.rm(dir,{recursive:true,force:true}));
    const file = name => path.join(dir,name);
    const original = await read(source('plan.json'));
    const parents = await checkpoints(original,250000);
    const {stages,evaluation} = expand(original,2);
    // synthetic confirmation on development data to preserve the holdout
    const plan = {file, parents, history:original.parents, stages, evaluation:[...evaluation.slice(0,24),...evaluation.slice(16,24)],
        id:digest('campaign integration'), config:{...config,decisions:32,batch:2,seedWorkers:2,evaluationWorkers:2,
            trainingSeed:288003000,evaluationSeed:290003000,confirmationSeed:299003000,gamesPerOpponent:2,
            confirmationGames:2,opponents:[{historical:100,tactical:0},{historical:0,tactical:100}]}};
    const limits = await resources(plan.config);
    for (let i=0;i<3;i++) await advance(plan,limits,Date.now()+180000);
    const report = (await read(file('250032_report.json'))).state;
    assert.ok(report.opponents.historical > 0);
    assert.equal(report.opponents.tactical,0);
    assert.ok((await read(file('250064_report.json'))).state.opponents.tactical > 0);
    const confirmation = (await read(file('confirmation.json'))).state;
    assert.equal(confirmation.summary.random.final.games,6);
    assert.equal(confirmation.final,250064);
    for (const m of [...plan.history,...parents]) assert.equal(await hashFile(m.checkpoint),m.sha256);
});

test('late simulator events stay out of the next resident episode', () => {
    const {Resident} = require('./resident');
    const sent = [];
    const host = {send: line => sent.push(line)};
    const first = Resident.prototype.player.call(host,0,10);
    first.send({type:'battle_end'});
    first.send({type:'event',line:'|debug|AfterMoveSecondarySelf'});
    assert.throws(() => first.send({type:'decision_accepted'}),/after battle end/);
    const second = Resident.prototype.player.call(host,0,11);
    second.send({type:'event',line:'|turn|1'});
    assert.equal(sent.length,2);
    assert.ok(sent[1].includes('|turn|1'));
});
