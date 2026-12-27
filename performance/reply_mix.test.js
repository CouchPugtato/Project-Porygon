'use strict';

const test=require('node:test');
const assert=require('node:assert/strict');
const {defensiveOption,teraOption,reply,diverse,endgame}=require('./reply_mix');

const msg={command:'/choose move 1 1, move 2 2',options:[
    {command:'/choose move 1 terastallize 2, move 2 2'},
    {command:'/choose move 1 terastallize 1, move 2 2'},
    {command:'/choose switch 3, move 2 2'},
]};

test('rare tera replies keep the original actions and targets',()=>{
    assert.equal(teraOption(msg,-1),1);
    assert.equal(teraOption(msg,2),2);
    assert.equal(teraOption(msg,0),0);
    assert.equal(reply(0,0),'defense');
    assert.equal(reply(1,0),'attack');
    assert.equal(reply(3,0),'raw');
});

test('switch replies require danger and a competitive legal option',()=>{
    const rows=[{index:-1,rank:0.5},{index:2,rank:0.48}];
    assert.equal(defensiveOption(msg,{index:-1,ko:[0,0]},rows),-1);
    assert.equal(defensiveOption(msg,{index:-1,ko:[0.5,0]},rows),2);
    rows[1].rank=0.2;
    assert.equal(defensiveOption(msg,{index:-1,ko:[1,1]},rows),-1);
});

test('the independent late budget uses public fainted identities once',()=>{
    const view={request:{side:{pokemon:Array(4).fill({condition:'1/2'})}},side:'p1',log:[]};
    view.log=['|faint|p2a: One','|faint|p2b: One','|faint|p2a: Two','|faint|p2b: Three','|faint|p1a: Four'];
    assert.equal(endgame(view),false);
    view.log.push('|faint|p2b: Four');
    assert.equal(endgame(view),true);
    view.log=[];
    view.request.side.pokemon.length=2;
    assert.equal(endgame(view),true);
});

test('candidate diversity preserves the incumbent and legal list',()=>{
    const options={commands:[msg.command,...msg.options.map(o=>o.command)]};
    const selected=diverse({request:{}},options,msg.command,4);
    assert.equal(selected[0],msg.command);
    assert.deepEqual(new Set(selected),new Set(options.commands));
});
