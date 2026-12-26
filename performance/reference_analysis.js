'use strict';

const {verified}=require('./native');
const {root,protocol,summarize}=require('./decision_audit');
const {estimate}=require('./rollout_report');
const {canonical}=require('./expanded_actions');
const {freeze}=require('./matched_scale');
const {digest}=require('../tools/entity_trial');

function locate(row,command) {
    const has=xs=>xs?.some(c=>canonical(c)===canonical(command));
    if (has(row.record.simulated)) return 'selection';
    if (has(row.shortlist)) return 'search budget';
    if (has(row.pool.map(x=>x.command))) return 'shortlist';
    return 'proposal';
}

function measure(position,result) {
    const {commands,record,view}=position;
    const {first,second,tests,choice,gain,gap}=result;
    if (commands[0]!==record.detail.played || digest(commands)!==digest(first.actions) ||
        !commands.includes(choice)||commands[0]===choice) throw Error('changed incumbent or alternatives');
    const seen=new Set();
    for (const [b,batch] of [first,second,...tests].entries()) {
        if (batch.rows.length!==8 || batch.effective<4 || batch.actions[0]!==commands[0] ||
            (b>=2 && (batch.actions.length!==2 || batch.actions[1]!==choice))) throw Error('unmatched reference');
        for (const trial of batch.rows) {
            if (seen.has(trial.seed)||!trial.reply||trial.scores.length!==batch.actions.length||
                trial.scores.some(x=>!Number.isFinite(x)||x<0||x>1||b>=2&&![0,0.5,1].includes(x)))
                throw Error('invalid continuation');
            seen.add(trial.seed);
        }
    }
    const rank=position.native.indexOf(choice)+1;
    const index=record.simulated?.indexOf(commands[0])??-1;
    const value=index>=0?record.estimate.means[index]:null;
    const actual=tests.reduce((s,b)=>s+b.rank.find(r=>r.command===commands[0]).value,0)/2;
    return {i:position.i,phase:position.phase,mode:position.mode,turn:view.turn,
        source:locate(position,choice),kind:result.kind,selected:gap>=0.05,rank:rank||null,
        played:commands[0],alternative:choice,gain,gap,stable:result.stable,
        repeated:result.gains.every(x=>x>0),outcome:position.outcome,value,actual,
        meanMs:record.ms,broader:commands.length,simulated:record.simulated?.length??0};
}

function groups(rows,key) {
    return Object.fromEntries(Object.entries(Object.groupBy(rows,r=>r[key])).map(([name,list])=>{
        const selected=list.filter(r=>r.selected);
        return [name,{n:list.length,recommended:selected.length,gain:estimate(selected.map(r=>r.gain)),
            contribution:estimate(rows.map(r=>r[key]===name&&r.selected?r.gain:0)),
            bothPositive:selected.filter(r=>r.repeated).length}];
    }));
}

function calibration(rows) {
    const available=rows.filter(r=>Number.isFinite(r.value));
    const bins=Object.groupBy(available,r=>Math.min(4,Math.floor(r.value*5)));
    const avg=(list,key)=>estimate(list.map(r=>r[key])).value;
    return {available:available.length,brier:estimate(available.map(r=>(r.value-r.outcome)**2)),
        bins:Object.entries(bins).map(([index,list])=>({index,n:list.length,forecast:avg(list,'value'),
            actual:avg(list,'outcome'),continuation:avg(list,'actual')}))};
}

async function report(n) {
    const {id}=await verified(root+'/protocol.json');
    const rows=[],results=[],positions=[];
    for (let i=0;i<n;i++) {
        const read=async name=>{
            const entry=await verified(root+'/'+i+'_'+name+'.json');
            if (entry.id!==id||entry.i!==i) throw Error('source mismatch');
            return entry.result;
        };
        const position=await read('position'),result=await read('reference');
        results.push(result);
        if (!position.invalid) positions.push(position);
        if (!result.invalid) rows.push(measure(position,result));
    }
    if (new Set(positions.map(r=>r.seed)).size!==positions.length) throw Error('duplicated battle');
    const selected=rows.filter(r=>r.selected);
    const summary=summarize(results);
    const counts=Object.fromEntries(['phase','mode','kind','source'].map(k=>[k,groups(rows,k)]));
    const decisionCounts=positions.flatMap(r=>r.trace);
    const data={id,summary,counts,calibration:calibration(rows),eligibility:'diagnostic only',
        validByPhase:Object.fromEntries(['opening','middle','late'].map(phase=>
            [phase,[rows.filter(r=>r.phase===phase).length,positions.filter(r=>r.phase===phase).length]])),
        sampled:positions.length,recorded:decisionCounts.length,forced:decisionCounts.filter(r=>r.detail.forced).length,
        nativeRecall:Object.fromEntries([1,3,5,10].map(k=>[k,estimate(selected.map(r=>Number(!!r.rank&&r.rank<=k)))])),
        costMs:estimate(rows.map(r=>r.meanMs)),rows};
    await freeze(root+'/analysis_'+n+'.json',data);
    console.log(JSON.stringify({...summary,validByPhase:data.validByPhase,recorded:data.recorded,forced:data.forced,
        sources:counts.source,calibration:data.calibration},null,2));
}

if (require.main===module) {
    const n=Number(process.argv[2]);
    if (!protocol.stages.includes(n)) throw Error('invalid stage');
    report(n).catch(e=>{console.error(e);process.exitCode=1;});
}
module.exports={measure,groups,locate,calibration};
