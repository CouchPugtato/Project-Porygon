'use strict';

const {root,protocol}=require('./decision_audit');
const {verified}=require('./native');
const {freeze}=require('./matched_scale');
const {estimate,wilson}=require('./rollout_report');
const {WeightedWorlds}=require('./weighted_worlds');
const {prior}=require('./rollout_world');
const {seedTuple}=require('../tools/counterfactual_rollout');
const {digest}=require('../tools/entity_trial');

function stability(rows) {
    const selected=rows.filter(r=>r.selected);
    const same=selected.filter(r=>r.stable);
    const uncertain=selected.filter(r=>!r.stable);
    const rate=list=>estimate(list.map(r=>r.gain));
    const policies={};
    for (const name of ['defense','attack','raw']) {
        policies[name]=estimate(selected.map(r=>r.byPolicy[name]));
    }
    return {positions:rows.length,recommendations:selected.length,
        rankingAgreement:wilson(same.length,selected.length),same:rate(same),changed:rate(uncertain),
        policies,gain:rate(selected),repeated:wilson(selected.filter(r=>r.repeated).length,selected.length),
        losses:wilson(selected.filter(r=>r.gain<0).length,selected.length)};
}

function policyGains(tests) {
    const groups=Object.groupBy(tests.flatMap(b=>b.rows),r=>r.policy);
    const gains={};
    for (const [key,list] of Object.entries(groups)) {
        const weight=list.reduce((s,r)=>s+r.weight,0);
        gains[key]=list.reduce((s,r)=>s+r.weight*(r.scores[1]-r.scores[0]),0)/weight;
    }
    return gains;
}

function qualify(summary,detail,coverage) {
    const failures=[];
    if (coverage<protocol.coverage) failures.push('insufficient reconstruction coverage');
    if (detail.recommendations<protocol.minimum) failures.push('insufficient independent decisions');
    if (!(detail.gain?.approximate95?.[0]>0)) failures.push('unconfirmed gain on new positions');
    if (!Object.values(detail.policies).every(p=>p?.value>0)) failures.push('response sensitivity');
    if (!(detail.rankingAgreement?.interval[0]>0.5)) failures.push('unstable recommendations across depths');
    if (!summary.passed) failures.push('original reference gate failed');
    return failures;
}

function agreedOnly(rows) {
    const recommendations=rows.filter(r=>r.selected&&r.stable);
    const gains=estimate(recommendations.map(r=>r.gain));
    const repeats=[0,1].map(i=>estimate(recommendations.map(r=>r.gains[i])));
    const tests=stability(recommendations);
    const passes=!!(gains?.n>=protocol.minimum && gains.approximate95[0]>0 &&
        repeats.every(r=>r.value>0) && Object.values(tests.policies).every(r=>r.value>0));
    return {gains,repeats,policies:tests.policies,passes};
}

async function reason(pool,position) {
    for (let b=0;b<4;b++) {
        const worlds=new WeightedWorlds(pool,seedTuple(position.seed,b,8));
        const stats=worlds.update(position.view,performance.now()+2000);
        if (worlds.worlds.length<8||stats.effective<4) {
            if (worlds.worlds.length===8) return 'low effective sample size';
            return Object.entries(stats.reasons).sort((a,b)=>b[1]-a[1])[0]?.[0]??'incomplete reconstruction';
        }
    }
    return 'not reproducible';
}

async function confirm() {
    const extra=root+'/confirmation';
    const base=await verified(root+'/protocol.json');
    const extension=await verified(extra+'/protocol.json');
    if (base.source!==extension.source || extension.offset!==1000 ||
        [base,extension].some(r=>digest(r.protocol)!==digest(protocol))) throw Error('reference protocol mismatch');
    const rows=[];
    const {measure,groups}=require('./reference_analysis');
    for (let i=250;i<1250;i++) {
        const [folder,plan]=i<1000?[root,base]:[extra,extension];
        const a=await verified(folder+'/'+i+'_position.json'),b=await verified(folder+'/'+i+'_reference.json');
        if ([a,b].some(r=>r.i!==i||r.id!==plan.id)) throw Error('incorrect extension source');
        if (b.result.invalid) continue;
        if (a.result.seed!==protocol.seed+10*i) throw Error('reused battle seed');
        rows.push({...measure(a.result,b.result),gains:b.result.gains,byPolicy:policyGains(b.result.tests)});
    }
    const agreed=agreedOnly(rows);
    const coverage=rows.length/1000;
    const tail=agreedOnly(rows.filter(r=>r.i>=1000));
    const result={source:[base.id,extension.id],coverage,agreed,tail,
        qualified:coverage>=protocol.coverage&&agreed.passes,
        sources:groups(rows.filter(r=>r.stable),'source'),trainingEligible:false};
    await freeze(extra+'/agreement.json',result);
    console.log(JSON.stringify(result,null,2));
}

async function gate(n) {
    if (n===1250) return confirm();
    const {id,rows,summary}=await verified(root+'/analysis_'+n+'.json');
    const original=await verified(root+'/report_'+n+'.json');
    if (original.id!==id||digest({id,...summary})!==digest(original)) throw Error('changed summary');
    const pool=await prior(),failures={};
    const byId=new Map(rows.map(r=>[r.i,r]));
    for (let i=0;i<n;i++) {
        const r=await verified(root+'/'+i+'_reference.json');
        if (r.i!==i||r.id!==id) throw Error('mismatched reference');
        if (r.result.invalid) {
            const p=await verified(root+'/'+i+'_position.json');
            if (p.i!==i||p.id!==id) throw Error('mismatched position');
            const key=r.result.invalid==='weak evidence'?await reason(pool,p.result):r.result.invalid;
            failures[key]=(failures[key]??0)+1;
        } else {
            byId.get(i).byPolicy=policyGains(r.result.tests);
            byId.get(i).gains=r.result.gains;
        }
    }
    // exclude previously viewed positions from the forward decision
    const priorCount=protocol.stages[protocol.stages.indexOf(n)-1]??0;
    const fresh=rows.filter(r=>r.i>=priorCount);
    const detail=stability(fresh);
    const coverage=fresh.length/(n-priorCount);
    const rejected=qualify(summary,detail,coverage);
    const result={id,n,priorCount,coverage,failures,detail,rejected,qualified:!rejected.length};
    if (n>=1000) {
        const agreed=agreedOnly(fresh);
        result.agreed={...agreed,qualified:agreed.passes&&coverage>=protocol.coverage};
    }
    await freeze(root+'/gate_'+n+'.json',result);
    console.log(JSON.stringify(result,null,2));
}
if (require.main===module) gate(Number(process.argv[2])).catch(e=>{console.error(e);process.exitCode=1;});
module.exports={qualify,stability,policyGains,agreedOnly};
