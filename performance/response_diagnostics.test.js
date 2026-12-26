'use strict';

const test=require('node:test');
const assert=require('node:assert/strict');
const {semantic,score}=require('./response_diagnostics');

test('response comparisons use move and switch identity across possible teams',()=>{
    const request={side:{pokemon:[{details:'Pikachu, L80'},{details:'Talonflame, L90'}]},
        active:[{moves:[{id:'protect'},{id:'thunderbolt'}]}]};
    const command=semantic(request,'/choose move 2 terastallize 1, switch 2');
    request.active[0].moves.reverse();
    request.side.pokemon.reverse();
    assert.equal(command,semantic(request,'/choose move 1 1 terastallize, switch 1'));
    assert.notEqual(command,semantic(request,'/choose move 1 2 terastallize, switch 1'));
});

test('response scoring retains unseen outcomes and combines equivalent guesses',()=>{
    const request={side:{pokemon:[]}};
    const a='protect 0 0,switch pikachu',b='thunderbolt 1 1,protect 0 0';
    const guesses=[a,b,a].map((command,i)=>({request,command,weight:i===1?0.4:0.3}));
    const rate=command=>score(guesses,{request,command},{opponent:{pokemon:[]}});
    assert.equal(rate(a).top1,1);
    assert.equal(rate(b).top1,0);
    assert.equal(rate(b).top3,1);
    assert.equal(rate(a).switchForecast,0.6);
    assert.equal(rate(b).teraActual,1);
    assert.equal(rate(a).teraActual,0);
    assert.equal(rate('pass,pass').unseen,1);
    assert.ok(Math.abs(rate(a).brier-0.32)<1e-9);
});
