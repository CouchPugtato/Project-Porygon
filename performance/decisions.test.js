'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const {opening} = require('./probes');
const {order} = require('./action_trial');
const {paired} = require('./decision_report');

test('the opening audit follows visible targets and semantic move names',()=>{
    const request = {side:{id:'p1',pokemon:[{details:'Pikachu, L80',stats:{atk:130,spa:145,spe:180}}]},
        active:[{moves:[{id:'thunderbolt',target:'normal'},{id:'quickattack',target:'normal'}]}]};
    const trace = [{line:'|switch|p2a: Foe|Garchomp, L80|100/100'},
        {line:'|switch|p2b: Other|Gyarados, L80|100/100'},
        {type:'request',payload:request}];
    const choose = command => opening([...trace,{type:'decision_accepted',command}]);
    const immune = choose('/choose move 1 1, switch 3');
    assert.equal(immune.immune,1);
    assert.equal(immune.damage,0);
    assert.equal(immune.preferred,0);
    const hit = choose('/choose move 1 2, switch 3');
    assert.equal(hit.preferred,1);
    assert.equal(hit.effective,1);
    assert.equal(hit.best,1);
    request.active[0].moves.reverse();
    assert.deepEqual(choose('/choose move 2 2, switch 3'),hit);
});

test('move shuffling preserves teams and pairs the two sides',()=>{
    const teams = Array.from({length:64},()=>[{moves:['a','b','c','d']}]);
    const before = structuredClone(teams);
    const seen = new Set();
    for (let i=0;i<128;i+=2) {
        const shuffled = order(teams,i,123);
        assert.deepEqual(order(teams,i+1,123),shuffled);
        const moves = shuffled[i/2][0].moves;
        assert.deepEqual([...moves].sort(),before[0][0].moves);
        assert.equal(shuffled[(i/2+1)%64],teams[(i/2+1)%64]);
        seen.add(moves.join(''));
    }
    assert.deepEqual(teams,before);
    assert.ok(seen.size>12);
});

test('matched scores retain side pairs and reject duplicate and unmatched games',()=>{
    const rows = Array.from({length:64},(_,index)=>{
        const teams = [Math.floor(index/2),31-Math.floor(index/2)];
        if (index%2) teams.reverse();
        return {model:123,seed:100,index,teams,result:index%2?'draw':'win'};
    });
    const control = rows.map(g=>({...g,result:'loss'}));
    assert.deepEqual(paired(rows,control).approximate95,[0.75,0.75]);
    assert.throws(()=>paired(rows,control.slice(1)));
    assert.throws(()=>paired(rows,[...control].reverse()));
    assert.throws(()=>paired([...rows,...rows],[...control,...control]));
});
 
test('decoder expansion resumes exactly and the control matches the original worker',
    {skip:process.env.PORYGON_ENTITY_INTEGRATION !== '1'},async t=>{
        const fs = require('node:fs/promises');
        const path = require('node:path');
        const os = require('node:os');
        const {train} = require('./run');
        const {digest,read} = require('../tools/entity_trial');
        const dir = await fs.mkdtemp(path.join(os.tmpdir(),'actions-'));
        t.after(()=>fs.rm(dir,{recursive:true,force:true}));
        const config = {...require('./trial.json'),batch:2,snapshotBatches:1,decisions:80,tacticalPercent:0};
        const {teams,parents} = await read(config.source);
        const executable = path.resolve('build-local/decisions/resident.exe');
        const lane = {index:0,wait:0,check:async()=>0};
        const run = (prefix,variant,worker=lane)=>train({
            file:name=>path.join(dir,prefix+name),id:digest([config,prefix,variant]),config,teams,
            options:variant == null ? {} : {executable,variant}
        },parents[0],worker);
        assert.equal((await run('original')).model.sha256,(await run('control',0)).model.sha256);
        let calls = 0;
        await assert.rejects(run('paused',3,{...lane,check:async()=>{
            if (++calls === 2) throw Error('pause');
            return 0;
        }}),/pause/);
        assert.equal((await run('paused',3)).model.sha256,(await run('clean',3)).model.sha256);
    });

test('the public stat table matches the simulator vocabulary',()=>{
    const fs = require('node:fs');
    const path = require('node:path');
    const {Dex} = require('../external/pokemon-showdown/dist/sim');
    const names = fs.readFileSync(path.resolve(__dirname,'../data/species_ids.txt'),'utf8').trim().split(/\s+/);
    const lines = fs.readFileSync(path.resolve(__dirname,'../src/public_stats.inc'),'utf8').split(/\r?\n/);
    for (const [i,name] of names.entries()) {
        const species = Dex.species.get(name);
        if (!species.exists) {
            assert.equal(lines[i],'');
            continue;
        }
        const {hp,def,spd,spe} = species.baseStats;
        assert.equal(lines[i].trim(),'['+(i+1)+'] = {"'+name+'",'+[hp,def,spd,spe].join(',')+'},');
    }
});

test('paired inference seeds cover the first draw range',()=>{
    const {pairedSeed} = require('./resident');
    const bins = Array(10).fill(0);
    for (let i=0;i<1024;i+=2) {
        let x = pairedSeed(347600000,i);
        assert.equal(x,pairedSeed(347600000,i+1));
        x ^= x << 13;
        x ^= x >>> 17;
        x ^= x << 5;
        bins[Math.floor((x>>>0)/4294967296*10)]++;
    }
    assert.ok(bins.every(n=>n>=25 && n<=85));
});
