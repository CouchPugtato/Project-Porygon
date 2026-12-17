'use strict';

const {Board,features}=require('./position');
const {verified}=require('./native');
const {root}=require('./search_data');
const {publish}=require('../tools/entity_trial');
const file='models/diagnostics/run_0492_position_value.json';

function predict(weights,x) {
    const hidden=weights.map(w=>Math.tanh(x.reduce((n,v,i)=>n+v*w[i],0)));
    const z=hidden.reduce((n,v,j)=>n+v*weights[j].at(-1),0);
    return 1/(1+Math.exp(-z));
}

function train(rows) {
    const width=rows[0].x.length;
    const weights=Array.from({length:8},(_,j)=>Array.from({length:width+1},(_,i)=>0.15*Math.sin(73*i+29*j*j+i*j)));
    for (let epoch=0;epoch<24;epoch++) {
        for (let k=0;k<rows.length;k++) {
            const {x,y}=rows[(k*7919+epoch)%rows.length];
            const step=(y-predict(weights,x))*0.02/(1+epoch/6);
            for (const w of weights) {
                const h=Math.tanh(x.reduce((n,v,i)=>n+v*w[i],0));
                const grad=step*w[width]*(1-h*h);
                for (let i=0;i<width;i++) w[i]+=grad*x[i];
                w[width]+=step*h;
            }
        }
    }
    return weights;
}

function assess(weights,games) {
    const bins=Array.from({length:5},()=>({count:0,prediction:0,outcome:0}));
    let brier=0,correct=0,count=0;
    const drops=[];
    for (const {rows,id} of games) {
        let prior;
        for (const {x,y,turn,command} of rows) {
            const p=predict(weights,x);
            const bin=bins[Math.min(4,Math.floor(p*5))];
            bin.count++;
            bin.prediction+=p;
            bin.outcome+=y;
            brier+=(p-y)**2;
            correct+=Number((p>=0.5)===(y>=0.5));
            count++;
            if (prior) drops.push({...prior,drop:prior.p-p,id});
            prior={p,turn,command};
        }
    }
    for (const b of bins) if (b.count) {b.prediction/=b.count;b.outcome/=b.count;}
    return {games:games.length,count,brier:brier/count,accuracy:correct/count,bins,
        largestDrops:drops.sort((a,b)=>b.drop-a.drop).slice(0,25)};
}

async function main() {
    const fit=[],test=[];
    for (let lane=0;lane<3;lane++) for (let block=0;block<8;block++) {
        const seed=491000000+lane*100000+block*1000;
        const data=await verified(root+'/'+seed+'.json');
        if (data.seed!==seed || data.games.length!==32) throw Error('incomplete collection');
        for (const {trace,index,score} of data.games) {
            const board=new Board(),rows=[];
            for (const [i,event] of trace.entries()) {
                if (typeof event==='string') board.event(event);
                else if (event.active) {
                    const x=features(board.view(event));
                    if (!x.every(Number.isFinite)) throw Error('invalid position '+seed+' '+index);
                    rows.push({x,y:score,turn:board.turn,command:trace[i+1]});
                }
            }
            (block<6?fit:test).push({rows,id:seed+'/'+index});
        }
    }
    const weights=train(fit.flatMap(g=>g.rows));
    const validation=assess(weights,test);
    console.log(validation.count,validation.brier,validation.accuracy,validation.bins);
    await publish(file,{weights,fitGames:fit.length,validation});
}
if (require.main===module) main().catch(e=>{console.error(e);process.exitCode=1;});
module.exports={predict,train,assess,file};
