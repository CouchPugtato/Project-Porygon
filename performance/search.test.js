'use strict';

const assert=require('node:assert/strict');
const test=require('node:test');
const {Board,features}=require('./position');
const {damage,choose}=require('./turn_search');
const {train,predict}=require('./search_value');
const {Dex}=require('../external/pokemon-showdown/dist/sim');

function position() {
    const b=new Board();
    for (const [id,name] of [['p1a','Pikachu'],['p1b','Arcanine'],['p2a','Gyarados'],['p2b','Golem']])
        b.event('|switch|'+id+': '+name+'|'+name+', L80|100/100');
    const side={id:'p1',pokemon:b.sides.p1.active.map((m,i)=>({details:i?'Arcanine, L80':'Pikachu, L80',
        condition:'200/200',stats:m.stats}))};
    const active=['thunderbolt','flamethrower'].map(id=>({moves:[{id}]}));
    return {b,request:{side,active}};
}

test('public damage survives a switch and a return',()=>{
    const {b,request}=position();
    b.event('|-damage|p2b: Golem|60/100');
    b.event('|switch|p2b: Blastoise|Blastoise, L80|100/100');
    b.event('|switch|p2b: Golem|Golem, L80|60/100');
    const view=b.view(request);
    assert.equal(view[1].hp,5.6);
    assert.ok(features(view).every(Number.isFinite));
    assert.equal(damage(view[0].active[0],view[1].active[1],Dex.moves.get('thunderbolt')),0);
});

test('search leaves public state intact and keeps unsupported commands',()=>{
    const {b,request}=position();
    const weights=train([{x:[1],y:1},{x:[-1],y:0}].map(r=>({...r,x:Array(10).fill(r.x[0])})));
    const msg={command:'/choose move 1 2, move 1 1',logp:-1,
        options:[{command:'/choose move 1 1, move 1 2',logp:-1}]};
    const before=structuredClone(b.sides);
    const result=choose(b,request,msg,weights);
    assert.equal(result.candidates,2);
    assert.deepEqual(result,choose(b,request,msg,weights));
    assert.deepEqual(before,b.sides);
    assert.equal(choose(b,request,{...msg,command:'/choose switch 3, move 1 2'},weights),null);
    assert.equal(choose(b,{forceSwitch:[true,true]},msg,weights),null);
});

test('position network learns a signed advantage',()=>{
    const weights=train(Array.from({length:64},(_,i)=>({x:[i%2?1:-1],y:i%2})));
    assert.ok(predict(weights,[1])>0.9 && predict(weights,[-1])<0.1);
});

test('native search accepts only ranked overrides and rejects training',{skip:!process.env.PORYGON_SEARCH_INTEGRATION},async()=>{
    const {SearchPlayer,executable}=require('./search_match');
    const {models}=require('./search_data');
    const {verified}=require('./native');
    const {file}=require('./search_value');
    const agent=new SearchPlayer((await models())[1],1,'cpu',null,{executable,mixInference:true});
    await agent.receive(-1,'ready');
    agent.weights=(await verified(file)).weights;
    agent.send('search');
    try {
        await agent.game(0,null,'native',493100000,0,'random');
        assert.ok(agent.stats.changed>0);
        await assert.rejects(agent.receive(-1,'update','update 1 1'),/worker exited/);
    } finally {await agent.close();}
});

test('confirmation requires a positive tactical lower bound and a stable random matchup',()=>{
    const {gate}=require('./search_review');
    const tactical={score:0.55,games:384,approximate95:[0.01,0.11]};
    const random={score:0.92,games:384,gain:0};
    assert.ok(gate({tactical,random}));
    assert.equal(gate({tactical:{...tactical,approximate95:[-0.01,0.12]},random}),false);
    assert.equal(gate({tactical,random:{...random,gain:-0.05}}),false);
    assert.equal(gate({tactical:{...tactical,games:192},random}),false);
});
