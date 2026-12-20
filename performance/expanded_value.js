'use strict';

const {predict,train}=require('./search_value');
const {load,summarize,means}=require('./expanded_report');
const {estimate}=require('./rollout_report');
const {dir,plan}=require('./expanded_pilot');
const {publish}=require('../tools/entity_trial');

function examples(sample) {
    // identical sampling depth for every action before elimination
    const scores=means(sample.panels[0].slice(0,plan.looks[0]));
    return sample.x.map((x,i)=>({x,y:scores[i]}));
}

function concordance(scores,held) {
    const pairs=[];
    for (let i=0;i<scores.length;i++) for (let j=0;j<i;j++) {
        if (held[i]===held[j]) continue;
        const product=(scores[i]-scores[j])*(held[i]-held[j]);
        pairs.push(product===0?0.5:Number(product>0));
    }
    return estimate(pairs)?.value??null;
}

function assess(rows) {
    // one vote per battle regardless of the number of untied pairs
    const ranking=estimate(rows.map(r=>r.rank).filter(v=>v!==null));
    const parent=estimate(rows.map(r=>r.held[r.choice]-r.held[0]));
    const teacher=estimate(rows.map(r=>r.held[r.choice]-r.held[1]));
    return {ranking,parent,teacher,passed:!!ranking?.approximate95 && ranking.value>=plan.ranking &&
        ranking.approximate95[0]>0.5 && parent.value>0 && teacher.value>0};
}

function diagnostic(states) {
    if (!summarize(states).trainingEligible) return {status:'blocked by search reliability'};
    const rows=[],folds=[];
    for (let fold=0;fold<3;fold++) {
        const training=states.filter(s=>s.index%3!==fold);
        const test=states.filter(s=>s.index%3===fold);
        const weights=train(training.flatMap(s=>examples(s.sample)));
        const predictions=test.map(({index,sample})=>{
            const scores=sample.x.map(x=>predict(weights,x));
            if (!scores.every(Number.isFinite)) throw Error('invalid prediction');
            const choice=scores.indexOf(Math.max(...scores));
            const held=means(sample.panels[1]);
            return {index,scores,held,choice,rank:concordance(scores,held)};
        });
        folds.push(assess(predictions));
        rows.push(...predictions);
    }
    const result=assess(rows);
    return {status:'evaluated',result,folds,rows,
        weights:result.passed?train(states.flatMap(s=>examples(s.sample))):null};
}

async function main() {
    const {id,states}=await load();
    const result=diagnostic(states);
    if (result.status==='evaluated') await publish(dir+'/action_value.json',{id,...result});
    console.log(result.status,result.result??'');
}
if (require.main===module) main().catch(e=>{console.error(e);process.exitCode=1;});
module.exports={examples,concordance,assess,diagnostic};

