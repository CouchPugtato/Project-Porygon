'use strict';

const {dir,file,plan}=require('./rollout_pilot');
const {verified}=require('./native');
const {digest,publish}=require('../tools/entity_trial');

const sum=values=>values.reduce((a,b)=>a+b,0);
const mean=values=>sum(values)/values.length;

function estimate(values) {
    if (!values.length) return null;
    const n=values.length,value=mean(values);
    const error=n>1?1.96*Math.sqrt(sum(values.map(x=>(x-value)**2))/(n*(n-1))):null;
    return {n,value,approximate95:error===null?null:[value-error,value+error]};
}

function wilson(wins,n) {
    if (!n) return null;
    const z=1.96,p=wins/n,d=1+z*z/n;
    const center=(p+z*z/(2*n))/d;
    const radius=z*Math.sqrt((p*(1-p)+z*z/(4*n))/n)/d;
    return {wins,n,rate:p,interval:[center-radius,center+radius]};
}

function evidence(state) {
    const all=state.panels.flat();
    if (new Set(all.map(r=>r.roster)).size!==all.length) throw Error('repeated roster');
    if (state.panels.length!==2 || state.panels.some(panel=>panel.length!==plan.worlds))
        throw Error('missing panel');
    for (const row of all) {
        if (row.scores.length!==3 || row.scores.some(x=>![0,0.5,1].includes(x)))
            throw Error('invalid outcome');
        if (new Set(state.commands).size!==row.branches-Number(state.panels.some(p=>p[0]===row)))
            throw Error('missing replay');
        for (let i=0;i<3;i++) if (row.scores[i]!==row.scores[state.commands.indexOf(state.commands[i])])
            throw Error('inconsistent duplicate action');
    }
    const gap=({scores})=>scores[1]-scores[0];
    const panels=state.panels.map(p=>mean(p.map(gap)));
    const actions=state.commands.map((command,i)=>{
        const scores=all.map(r=>r.scores[i]);
        const wins=scores.filter(x=>x===1).length;
        return {command,score:mean(scores),win:wilson(wins,scores.length),draws:scores.filter(x=>x===0.5).length};
    });
    return {key:state.key,side:state.side,reference:state.reference,actions,panels,
        paired:estimate(all.map(gap)),unchanged:all.filter(r=>!gap(r)).length};
}

function association(signs) {
    if (!signs.length) return null;
    // fixed panel totals under a random permutation of opening identities
    const n=signs.length,a=sum(signs.map(r=>r[0])),b=sum(signs.map(r=>r[1]));
    const overlap=sum(signs.map(([x,y])=>x*y));
    function choose(m,k) {
        let count=1;
        for (let i=1;i<=k;i++) count*=(m-i+1)/i;
        return count;
    }
    let tail=0;
    for (let k=overlap;k<=Math.min(a,b);k++) tail+=choose(a,k)*choose(n-a,b-k);
    return {teacherFirst:a,teacherSecond:b,bothTeacher:overlap,oneSidedP:Math.min(1,tail/choose(n,b))};
}

function agreement(rows) {
    const paired=rows.map(r=>r.panels);
    const decisive=paired.filter(([a,b])=>a && b);
    const same=decisive.filter(([a,b])=>a*b>0).length;
    const signs=wilson(same,decisive.length);
    // a tied first panel keeps the original policy
    const heldOutGain=estimate(paired.map(([a,b])=>a>0?b:0));
    const versusTeacher=estimate(paired.map(([a,b])=>a>0?0:-b));
    const bothTied=paired.filter(([a,b])=>!a&&!b).length;
    const teacher=decisive.map(([a,b])=>[Number(a>0),Number(b>0)]);
    const p=mean(teacher.map(r=>r[0])),q=mean(teacher.map(r=>r[1]));
    return {signs,association:association(teacher),bothTied,oneTied:paired.length-decisive.length-bothTied,
        independentAgreement:decisive.length?p*q+(1-p)*(1-q):null,heldOutGain,versusTeacher,
        passed:decisive.length>=plan.minimumDecisive && signs.interval[0]>plan.minimumAgreementLower};
}

function sensitivity(states) {
    // worst case outcomes for sampled worlds lost during branch execution
    const bounds=states.map(state=>{
        const outcomes=state.panels.flat();
        const delta=sum(outcomes.map(r=>r.scores[1]-r.scores[0]));
        const missing=sum(Object.entries(state.rejected)
            .filter(([reason])=>/^(root|continuation) /.test(reason) || ['outside legal shortlist','choice rejected','turn limit','no pending request'].includes(reason))
            .map(([,count])=>count));
        return [(delta-missing)/(outcomes.length+missing),(delta+missing)/(outcomes.length+missing)];
    });
    return [0,1].map(i=>mean(bounds.map(b=>b[i])));
}

function summarize(states) {
    const rows=states.filter(s=>s.usable).map(evidence);
    if (rows.length!==plan.positions || new Set(rows.map(r=>r.key)).size!==rows.length)
        throw Error('incomplete pilot');
    const rejected={};
    for (const state of states) for (const [reason,n] of Object.entries(state.rejected))
        rejected[reason]=(rejected[reason]??0)+n;
    const all=states.flatMap(s=>s.panels.flat());
    const branches=sum(all.map(r=>r.branches));
    const repeats=sum(states.flatMap(s=>s.panels.map(p=>Number(p.length>0))));
    const simulated=rows.map(r=>r.actions[1].score);
    // recorded games used another opponent so this difference also includes opponent strength
    const historical=rows.map(r=>({win:1,loss:0,draw:0.5})[r.reference]);
    if (historical.some(x=>x===undefined)) throw Error('unknown reference outcome');
    const gap=rows.map(r=>r.paired.value);
    const usable=states.filter(s=>s.usable);
    const prefix=[2,4,8].map(n=>{
        const partial=usable.map(s=>({panels:s.panels.map(p=>mean(p.slice(0,n).map(r=>r.scores[1]-r.scores[0])))}));
        const {signs,oneTied,bothTied}=agreement(partial);
        return {n,signs,oneTied,bothTied};
    });
    return {examined:states.length,usable:rows.length,rejected,acceptedWorlds:all.length,branches,repeats,
        agreement:agreement(rows),prefix,rejectionBounds:sensitivity(usable),
        distinctResidual:rows.filter(r=>!r.actions.slice(0,2).some(a=>a.command===r.actions[2].command)).length,
        teacherGap:estimate(gap),residualGap:estimate(rows.map(r=>r.actions[2].score-r.actions[0].score)),
        bySide:['p1','p2'].map(side=>estimate(rows.filter(r=>r.side===side).map(r=>r.paired.value))),
        fractionUnchanged:sum(rows.map(r=>r.unchanged))/(2*plan.worlds*rows.length),
        historicalTactical:mean(historical),simulatedDefense:mean(simulated),
        descriptiveDifference:estimate(simulated.map((x,i)=>x-historical[i])),rows};
}

async function report() {
    const manifest=await verified(dir+'/plan.json');
    const done=await verified(dir+'/complete.json');
    if (manifest.id!==done.id || digest(plan)!==digest(manifest.plan)) throw Error('plan mismatch');
    const states=[];
    for (let i=0;i<done.examined;i++) {
        const state=await verified(file(i));
        if (!state.complete || state.key!==manifest.keys[i] || state.id!==digest([manifest.id,state.key]))
            throw Error('unverified position '+i);
        states.push(state);
    }
    const {rows,...summary}=summarize(states);
    await publish(dir+'/report.json',{id:done.id,summary,rows});
    console.log(JSON.stringify(summary,null,2));
}
if (require.main===module) report().catch(e=>{console.error(e);process.exitCode=1;});
module.exports={sensitivity,evidence,estimate,wilson,agreement,summarize};

