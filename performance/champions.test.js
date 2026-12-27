'use strict';

const assert=require('node:assert/strict');
const test=require('node:test');
const {verified}=require('./native');
const {load,reference,previous,player}=require('./champions');
const {resources}=require('./scheduler');
const {play,results}=require('../tools/exhibition');
const enabled=process.env.PORYGON_CHAMPION_TESTS==='1';

test('local scores separate forfeits and unrelated policies',()=>{
    const policy={id:'p',name:'test'};
    const win={id:'p',format:'gen9randomdoublesbattle',rated:false,trainingEligible:false,result:'win'};
    assert.equal(results([],policy).score,null);
    const rows=[win,{...win,result:'draw'},{...win,forfeit:true},{...win,id:'other'},{...win,rated:true}];
    assert.deepEqual(results(rows,policy),{policy:'test',games:2,wins:1,draws:1,losses:0,forfeits:1,score:0.75});
});

test('the previous policy keeps the original pool and no extra reviews',async()=>{
    const ctx={manifest:{reference:'previous'},pool:{}};
    const old=await reference(ctx,previous);
    assert.equal(old.pool,ctx.pool);
    assert.equal(old.settings,null);
    await assert.rejects(reference(ctx,'unknown'));
});

test('the exhibition policy reproduces the archived review choices',{skip:!enabled},async()=>{
    const context=await load();
    const {ctx}=context;
    const old=await reference(ctx,previous);
    const {gate}=await resources(require('./trial.json'));
    const check=()=>gate.waitForCapacity(()=>true);
    const {games}=await verified('models/diagnostics/run_0577_adaptive_review/1_screen_champion/0_0.json');
    const row=games[0];
    const agent=await player(context,row.lane,row.search,check);
    let other;
    try {
        other=await player({ctx,policy:old},row.lane,row.search,check);
        const game=await agent.game(0,null,'native',row.seed,row.index,'historical',other);
        const choices=rows=>rows.map(r=>[r.turn,r.choice,r.review?.played,r.review?.reason]);
        assert.equal((game.result.reward+1)/2,row.score);
        assert.deepEqual(choices(agent.records),choices(row.records));
        assert.equal(other.records.some(r=>r.review),false);
    } finally {await Promise.all([agent.close(),other?.close()]);}
});

test('both exhibition seats finish without writing human results',{skip:!enabled},async()=>{
    const context=await load();
    context.limits=await resources(require('./trial.json'));
    for (const side of ['p1','p2']) {
        const match={side,lane:0,turn:0,send(message) {
            if (!message.includes('|request|')) return;
            const request=JSON.parse(message.split('|request|')[1]);
            assert.equal(request.side.name,'Trainer');
            if (!request.wait) match.streams[side==='p1'?'p2':'p1'].write('default');
        }};
        const result=await play(match,context);
        assert.equal(result.policy,'run_0577');
        assert.ok(result.decisions>0);
        assert.ok(['win','loss','draw'].includes(result.result));
        assert.equal(result.rated,false);
    }
});
