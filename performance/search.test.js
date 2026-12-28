'use strict';

const assert=require('node:assert/strict');
const test=require('node:test');
const {Board,features}=require('./position');
const {damage,choose}=require('./turn_search');
const {train,predict}=require('./search_value');
const {Dex}=require('../external/pokemon-showdown/dist/sim');

function position() {
    const board=new Board();
    for (const [id,name] of [['p1a','Pikachu'],['p1b','Arcanine'],['p2a','Gyarados'],['p2b','Golem']])
        board.event('|switch|'+id+': '+name+'|'+name+', L80|100/100');
    const side={id:'p1',pokemon:board.sides.p1.active.map((pokemon,index)=>({details:index?'Arcanine, L80':'Pikachu, L80',
        condition:'200/200',stats:pokemon.stats}))};
    const active=['thunderbolt','flamethrower'].map(id=>({moves:[{id}]}));
    return {board,request:{side,active}};
}

test('public damage survives a switch and a return',()=>{
    const {board,request}=position();
    board.event('|-damage|p2b: Golem|60/100');
    board.event('|switch|p2b: Blastoise|Blastoise, L80|100/100');
    board.event('|switch|p2b: Golem|Golem, L80|60/100');
    const view=board.view(request);
    assert.equal(view[1].hp,5.6);
    assert.ok(features(view).every(Number.isFinite));
    assert.equal(damage(view[0].active[0],view[1].active[1],Dex.moves.get('thunderbolt')),0);
});

test('search leaves public state intact and keeps unsupported commands',()=>{
    const {board,request}=position();
    const weights=train([{x:[1],y:1},{x:[-1],y:0}].map(row=>({...row,x:Array(10).fill(row.x[0])})));
    const message={command:'/choose move 1 2, move 1 1',logp:-1,
        options:[{command:'/choose move 1 1, move 1 2',logp:-1}]};
    const before=structuredClone(board.sides);
    const result=choose(board,request,message,weights);
    assert.equal(result.candidates,2);
    assert.deepEqual(result,choose(board,request,message,weights));
    assert.deepEqual(before,board.sides);
    assert.equal(choose(board,request,{...message,command:'/choose switch 3, move 1 2'},weights),null);
    assert.equal(choose(board,{forceSwitch:[true,true]},message,weights),null);
});

test('position network learns a signed advantage',()=>{
    const weights=train(Array.from({length:64},(_,index)=>({x:[index%2?1:-1],y:index%2})));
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
