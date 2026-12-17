'use strict';

const {Dex}=require('../external/pokemon-showdown/dist/sim');
const {Board,features}=require('./position');
const {train,predict}=require('./search_value');
const {damage}=require('./turn_search');
const {root}=require('./search_data');
const {verified}=require('./native');
const {publish}=require('../tools/entity_trial');

const file='models/diagnostics/run_0496_response_network.json';

function inputs([own,foe]) {
    const x=[1];
    for (const m of [...own.active,...foe.active]) x.push(m.hp,m.stats.spe/300,Number(Boolean(m.status)));
    for (const user of foe.active) {
        const moves=user.moves.map(id=>Dex.moves.get(id));
        for (const target of own.active) {
            const stab=user.types.map(type=>({type,category:user.stats.atk>user.stats.spa?'Physical':'Special',basePower:80}));
            x.push(Math.min(2,Math.max(0,...stab.map(m=>damage(user,target,m)))),
                Math.min(2,Math.max(0,...moves.map(m=>damage(user,target,m)))));
        }
        x.push(Number(moves.some(m=>m.target.startsWith('allAdjacent'))));
    }
    return x;
}

// one class for each combination of left right spread and other
function response(events,id) {
    const labels=[null,null];
    for (const event of events) {
        const [,kind,user,move,target]=event.split('|');
        if (kind!=='move' || user.startsWith(id)) continue;
        const i=Number(user[2]==='b');
        if (labels[i]!==null) continue;
        const m=Dex.moves.get(move);
        labels[i]=m.target.startsWith('allAdjacent')?2:target?.startsWith(id)?Number(target[2]==='b'):3;
    }
    return labels.includes(null)?null:4*labels[0]+labels[1];
}

function forward(net,x) {
    const dot=(a,b)=>a.reduce((n,v,i)=>n+v*b[i],0);
    const hidden=net.input.map(w=>Math.tanh(dot(w,x)));
    const logits=net.output.map(w=>dot(w,hidden));
    const peak=Math.max(...logits);
    const raw=logits.map(v=>Math.exp(v-peak));
    const sum=raw.reduce((a,b)=>a+b);
    return {hidden,p:raw.map(v=>v/sum)};
}

function fit(rows) {
    let seed=496;
    const matrix=(n,m)=>Array.from({length:n},()=>Array.from({length:m},()=>{
        seed=(Math.imul(seed,1664525)+1013904223)>>>0;
        return 0.3*(seed/4294967296-0.5);
    }));
    const net={input:matrix(16,rows[0].x.length),output:matrix(16,16)};
    for (let epoch=0;epoch<16;epoch++) for (const {x,label} of rows) {
        const {hidden,p}=forward(net,x);
        const rate=0.025/(1+epoch/5);
        for (let j=0;j<hidden.length;j++) {
            let grad=0;
            for (let k=0;k<p.length;k++) {
                const delta=rate*(Number(k===label)-p[k]);
                grad+=net.output[k][j]*delta;
                net.output[k][j]+=delta*hidden[j];
            }
            for (let k=0;k<x.length;k++) net.input[j][k]+=grad*(1-hidden[j]**2)*x[k];
        }
    }
    return net;
}

function evaluate(net,rows,prior) {
    let nll=0,base=0,correct=0;
    for (const {x,label} of rows) {
        const {p}=forward(net,x);
        nll-=Math.log(p[label]);
        base-=Math.log(prior[label]);
        correct+=Number(p.indexOf(Math.max(...p))===label);
    }
    return {pairs:rows.length,nll:nll/rows.length,constantNll:base/rows.length,accuracy:correct/rows.length};
}

function value(model,x) {
    const p=predict(model.weights,x);
    return 1/(1+Math.exp(-model.offset-model.scale*Math.log(p/(1-p))));
}

async function main() {
    const rows=[[],[],[]],positions=[[],[],[]],moves={};
    for (let lane=0;lane<3;lane++) for (let block=0;block<8;block++) {
        const seed=491000000+lane*100000+block*1000;
        const data=await verified(root+'/'+seed+'.json');
        if (data.seed!==seed || data.games.length!==32) throw Error('incomplete data');
        const split=block<5?0:block===5?1:2;
        for (const {trace,score} of data.games) {
            const board=new Board();
            for (const [i,event] of trace.entries()) {
                if (typeof event==='string') {board.event(event);continue;}
                if (!event.active) continue;
                const view=board.view(event);
                positions[split].push({x:features(view),y:score});
                if (!view.every(t=>t.active.length===2 && t.active.every(m=>m.hp))) continue;
                const events=[];
                for (let j=i+2;j<trace.length && typeof trace[j]==='string';j++) events.push(trace[j]);
                const label=response(events,event.side.id);
                if (label!==null) rows[split].push({x:inputs(view),label});
                if (split) continue;
                for (const line of events) {
                    const [,kind,user,name]=line.split('|');
                    if (kind!=='move'||user.startsWith(event.side.id)) continue;
                    const move=Dex.moves.get(name);
                    if (!move.basePower) continue;
                    for (const type of view[1].active[Number(user[2]==='b')].types) {
                        const pool=moves[type]??={};
                        pool[move.id]=(pool[move.id]??0)+1;
                    }
                }
            }
        }
    }
    const net=fit(rows[0]);
    const prior=Array(16).fill(1);
    for (const r of rows[0]) prior[r.label]++;
    const validation=evaluate(net,rows[2],prior.map(n=>n/(rows[0].length+16)));
    const model={weights:train(positions[0]),offset:0,scale:1};
    const calibration=positions[1].map(({x,y})=>{
        const p=predict(model.weights,x);
        return {z:Math.log(p/(1-p)),y};
    });
    for (let i=0;i<100;i++) {
        let ds=0,db=0;
        for (const {z,y} of calibration) {
            const error=y-1/(1+Math.exp(-model.offset-model.scale*z));
            db+=error;
            ds+=error*z;
        }
        model.offset+=db/calibration.length;
        model.scale+=ds/calibration.length;
    }
    const brier=fn=>positions[2].reduce((s,r)=>s+(fn(r.x)-r.y)**2,0)/positions[2].length;
    validation.raw=brier(x=>predict(model.weights,x));
    validation.calibrated=brier(x=>value(model,x));
    console.log(validation,model.scale,model.offset);
    await publish(file,{net,moves,model,validation});
}

if (require.main===module) main().catch(e=>{console.error(e);process.exitCode=1;});
module.exports={file,inputs,forward,response,value};
