'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const {execFile} = require('node:child_process');
const {promisify} = require('node:util');
const {accepted,dir} = require('./demonstrations');
const {frozen} = require('./decisions');
const {read} = require('../tools/entity_trial');
const {hashFile} = require('../tools/tactical_teacher_smoke');

test('only complete teacher battles contribute accepted decisions',()=>{
    const lines = ['battle_start','request','decision_accepted','terminal','battle_end','event']
        .map(type=>JSON.stringify({type,battle_id:'example'}));
    const row = accepted(lines);
    assert.equal(row.decisions,1);
    assert.equal(row.text.trim().split('\n').length,5);
    assert.throws(()=>accepted(lines.slice(0,4)));
    assert.throws(()=>accepted(lines.filter((_,i)=>i!==2)));
    assert.throws(()=>accepted(lines.map((s,i)=>i===2?s.replace('example','other'):s)));
});

test('teacher replay preserves the parent and rejects an invalid target',
    {skip:process.env.PORYGON_IMITATION_INTEGRATION !== '1'},async t=>{
        const tmp = await fs.mkdtemp(path.join(os.tmpdir(),'imitation-'));
        t.after(()=>fs.rm(tmp,{recursive:true,force:true}));
        const file = name=>path.join(tmp,name);
        const {models:[model]} = await frozen();
        for (const split of ['train','validation']) {
            let text = '';
            for (let i=0;i<4;i++) text += (await read(path.join(dir,split+i+'.json'))).state.text;
            await fs.writeFile(file(split),text);
        }
        const fit = name=>promisify(execFile)(path.resolve('build-local/action-tests/entity_imitation.exe'),
            [model.checkpoint,model.contract,file('train'),file('validation'),file(name),'a'.repeat(64)],
            {windowsHide:true,timeout:60000});
        const {stdout} = await fit('student');
        const rows = stdout.trim().split(/\r?\n/).map(s=>JSON.parse(s));
        assert.ok(rows.at(-1).validation_nll < rows[0].nll);
        await fit('replica');
        assert.equal(await hashFile(file('student')),await hashFile(file('replica')));
        assert.equal(await hashFile(model.checkpoint),model.sha256);
        const parent = await fs.readFile(model.checkpoint);
        const student = await fs.readFile(file('student'));
        // weights and both optimizer buffers share the same prefix
        const size = data=>Number(data.readBigUInt64LE(48));
        const offset = data=>data.length-3*size(data);
        assert.ok(size(student)>size(parent));
        for (let i=0;i<3;i++) {
            const start = offset(student)+i*size(student);
            const old = offset(parent)+i*size(parent);
            assert.ok(student.subarray(start,start+size(parent)).equals(parent.subarray(old,old+size(parent))));
        }
        const lines = (await fs.readFile(file('train'),'utf8')).trim().split('\n').map(s=>JSON.parse(s));
        lines.find(r=>r.type==='decision_accepted').command = '/choose move 1 9';
        await fs.writeFile(file('train'),lines.map(m=>JSON.stringify(m)+'\n').join(''));
        await assert.rejects(fit('invalid'),/invalid demonstration/);
        await assert.rejects(fs.access(file('invalid')),{code:'ENOENT'});
    });
