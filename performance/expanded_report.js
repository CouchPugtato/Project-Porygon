'use strict';

const {file,dir,plan,race,next}=require('./expanded_pilot');
const {estimate,wilson,agreement}=require('./rollout_report');
const {canonical}=require('./expanded_actions');
const {digest,publish}=require('../tools/entity_trial');
const {verified}=require('./native');

const sum=xs=>xs.reduce((a,b)=>a+b,0);
const means=panel=>panel[0].scores.map((_,i)=>estimate(panel.map(r=>r.scores[i]).filter(x=>x!==null)).value);

function verify(state) {
    const {index,phase,sample}=state;
    const {panels,commands,attempts,rejected,x}=sample;
    const width=commands.length;
    if (!state.complete || phase!==plan.phases[index] || width<4 || width>5 ||
        new Set(commands.map(canonical)).size!==width || x.length!==width ||
        x.some(r=>r.length!==20||!r.every(Number.isFinite)) || panels.length!==2) throw Error('invalid sample '+index);
    const progress={commands,panels:[[],[]]};
    const seeds=new Set();
    for (const [p,panel] of panels.entries()) {
        for (const [i,row] of panel.entries()) {
            const ids=next(progress,p);
            if (!ids.length || row.branches!==ids.length+Number(!i) || !row.roster || seeds.has(row.seed) ||
                row.scores.length!==width || row.scores.some((s,j)=>ids.includes(j)?![0,0.5,1].includes(s):s!==null))
                throw Error('invalid branch coverage '+index);
            progress.panels[p].push(row);
            seeds.add(row.seed);
        }
        if (next(progress,p).length) throw Error('incomplete panel '+index);
    }
    if (seeds.size+sum(Object.values(rejected))!==sum(attempts)) throw Error('attempt mismatch '+index);
}

function inspect(state) {
    verify(state);
    const {index,phase,sample}=state;
    const {panels,commands,key,turn,screened,legal,kinds,residual}=sample;
    const [search,test]=panels;
    const {expanded,baseline,count}=race(search,commands.length);
    const winner=expanded[0],challenger=expanded.find(i=>i!==0);
    const scores=means(search.slice(0,plan.looks.at(-1))),held=means(test);
    const two=means(search.slice(0,count));
    const best=Math.max(...held),old=Math.max(...held.slice(0,2));
    const seen=new Set(search.map(r=>r.roster));
    const fresh=test.filter(r=>!seen.has(r.roster));
    const margin=scores[challenger]-scores[0];
    const actual=held[challenger]-held[0];
    const bestIds=held.flatMap((v,i)=>v===best?[i]:[]);
    return {index,key,phase,turn,legal,screened,winner,challenger,baseline,width:commands.length,
        kind:kinds[winner],tera:commands[winner].includes('terastallize'),
        offeredTera:commands.some(c=>c.includes('terastallize')),residualOffered:commands.includes(residual),
        selectedNew:winner>1,newStrictWin:best>old,newChosenWin:winner>1&&held[winner]>old,
        bestMatch:bestIds.includes(winner),uniqueBest:bestIds.length===1,
        parent:held[winner]-held[0],teacher:held[winner]-held[1],gain:held[winner]-held[baseline],
        baselineGain:held[baseline]-held[0],ceiling:best-held[0],oldCeiling:old-held[0],
        panels:[margin,actual],two:[two[1]-two[0],held[1]-held[0]],
        fresh:fresh.length,freshGap:estimate(fresh.map(r=>r.scores[challenger]-r.scores[0]))?.value??null,
        held,scores,branches:sum(panels.flat().map(r=>r.branches)),saved:2*count};
}

function evaluate(rows) {
    const n=rows.length;
    const metric=k=>estimate(rows.map(r=>r[k]));
    const count=k=>rows.filter(r=>r[k]).length;
    const {signs,oneTied,bothTied,association}=agreement(rows);
    const baseline=agreement(rows.map(r=>({panels:r.two})));
    const fresh=rows.filter(r=>r.fresh).map(r=>({panels:[r.panels[0],r.freshGap]}));
    const unique=rows.filter(r=>r.uniqueBest);
    return {n,signs,oneTied,bothTied,association,baselineSigns:baseline.signs,
        uniqueTop:wilson(unique.filter(r=>r.bestMatch).length,unique.length),
        bestOrTied:count('bestMatch'),freshSigns:agreement(fresh).signs,freshDraws:sum(rows.map(r=>r.fresh)),
        selectedNew:count('selectedNew'),newStrictWin:count('newStrictWin'),newChosenWin:count('newChosenWin'),
        offeredTera:count('offeredTera'),selectedTera:count('tera'),residualOffered:count('residualOffered'),
        legal:metric('legal').value,screened:metric('screened').value,
        parent:metric('parent'),teacher:metric('teacher'),gain:metric('gain'),baselineGain:metric('baselineGain'),
        ceiling:metric('ceiling'),oldCeiling:metric('oldCeiling')};
}

function checks(result) {
    // the chosen alternative is frozen before the evaluation panel
    return {decisive:(result.signs?.n??0)>=plan.decisive,agreement:(result.signs?.rate??0)>=plan.agreement,
        lower:(result.signs?.interval[0]??0)>plan.lower,ceiling:result.ceiling.value>=plan.ceiling,
        parent:result.parent.value>=plan.parent,teacher:result.teacher.value>=plan.teacher,
        improvement:result.gain.value>0};
}

function summarize(states) {
    const rows=states.map(inspect);
    if (rows.length!==plan.phases.length || rows.some((r,i)=>i!==r.index) ||
        new Set(rows.map(r=>r.key)).size!==rows.length || new Set(states.map(s=>s.sample.seed)).size!==rows.length)
        throw Error('invalid position set');
    const overall=evaluate(rows);
    const tests=checks(overall);
    const byStage=Object.fromEntries([...new Set(plan.phases)].map(p=>[p,evaluate(rows.filter(r=>r.phase===p))]));
    const combine=objects=>{
        const total={};
        for (const obj of objects) for (const [k,v] of Object.entries(obj)) total[k]=(total[k]??0)+v;
        return total;
    };
    return {trainingEligible:Object.values(tests).every(Boolean),tests,overall,byStage,
        skipped:combine(states.map(s=>s.skips)),rejected:combine(states.map(s=>s.sample.rejected)),
        retries:combine(states.map(s=>s.sample.retries)),replayChecks:2*rows.length,
        branches:sum(rows.map(r=>r.branches)),sharedBaselineBranches:sum(rows.map(r=>r.saved+2*plan.holdout)),rows};
}

async function load() {
    const manifest=await verified(dir+'/plan.json');
    const done=await verified(dir+'/complete.json');
    if (manifest.id!==done.id || digest(plan)!==digest(manifest.plan)) throw Error('plan changed');
    const states=[];
    for (let i=0;i<plan.phases.length;i++) {
        const state=await verified(file(i));
        if (state.id!==digest([done.id,i])) throw Error('position identity mismatch');
        states.push(state);
    }
    if (done.checksum!==digest(states)) throw Error('changed rollout data');
    return {id:done.id,states};
}

async function report() {
    const {id,states}=await load();
    const {rows,...summary}=summarize(states);
    await publish(dir+'/report.json',{id,summary,rows});
    console.log(JSON.stringify(summary,null,2));
}
if (require.main===module) report().catch(e=>{console.error(e);process.exitCode=1;});
module.exports={load,verify,inspect,evaluate,checks,summarize,means};

