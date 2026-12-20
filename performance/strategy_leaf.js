'use strict';

const {fromView}=require('./strategy_features');
const {value}=require('./strategy_value');
const {Encoder}=require('./strategy_samples');
const {digest}=require('../tools/entity_trial');

class Leaf {
    constructor(parent,net) {
        this.net=net;
        this.cache=new Map();
        if (net.kind==='encoder') this.encoder=new Encoder(parent);
    }
    async start() {await this.encoder?.start();}
    async close() {await this.encoder?.close();}
    async evaluate(view) {
        const x=fromView(view);
        // identical public network inputs always produce identical values
        const key=digest(this.encoder?view:x);
        if (this.cache.has(key)) return {...this.cache.get(key),cached:true};
        const embedding=this.encoder?(await this.encoder.read(view)).embedding:undefined;
        const score=value(this.net,{x,embedding});
        if (!Number.isFinite(score)) throw Error('invalid strategic score');
        // immediate knockout and priority threats from the two pressure vectors
        const unstable=x[11]+x[21]+x[15]+x[25]>0;
        const result={score,unstable,cached:false};
        if (this.cache.size>=256) this.cache.delete(this.cache.keys().next().value);
        this.cache.set(key,result);
        return result;
    }
}

function responses(index) {
    return ['defense','attack','defense','raw'][index%4];
}

function needsMore(rows) {
    const n=rows.length;
    for (let i=1;i<rows[0].scores.length;i++) {
        const differences=rows.map(r=>r.scores[i]-r.scores[0]);
        const mean=differences.reduce((a,b)=>a+b)/n;
        const se=Math.sqrt(differences.reduce((a,b)=>a+(b-mean)**2,0)/(n*(n-1)));
        if (se>0.02 && mean+1.5*se>0.025 && mean-1.5*se<0.025) return true;
    }
    return false;
}

module.exports={Leaf,responses,needsMore};

