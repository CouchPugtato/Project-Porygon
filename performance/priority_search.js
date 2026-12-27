'use strict';

const {fromView}=require('./strategy_features');
const {canonical}=require('./expanded_actions');
const {category}=require('./interventions');

const speed=new Set(['tailwind','trickroom','icywind','electroweb','thunderwave','bulldoze','stringshot','scaryface']);

function speedControl(request,command) {
    return canonical(command).split(/,\s*/).some((part,i)=>{
        const [kind,n]=part.split(' ');
        return kind==='move'&&speed.has(request.active[i]?.moves[n-1]?.id);
    });
}

function signals(view,record,options,played,x=fromView(view)) {
    const top=[played,...options.commands.slice(0,3)];
    const estimates=record.estimate?.means??options.scores??[];
    const [best,next]=[...estimates].sort((a,b)=>b-a);
    const uncertain=best-next<=0.05||record.estimate?.error>0.04;
    // the two pressure vectors contain knockout and focus opportunities for each side
    const knockouts=Math.max(x[11],x[21]);
    const focus=x[18]+x[28]>0;
    const commitment=top.some(c=>c.includes('terastallize')||c.includes('switch '));
    const control=top.some(c=>speedControl(view.request,c));
    const disagreement=record.agreement===false||played!==record.tactical;
    const score=Number(disagreement)+Number(uncertain)+Number(commitment)+Number(control)+
        Number(focus)+Math.min(2,knockouts);
    return {score,knockouts,focus,commitment,control,disagreement,uncertain};
}

function priorityActions(view,options,played,width) {
    const pool=[...options.commands,...(options.proposal?.screened??[])];
    const actions=new Map();
    const kinds=new Set();
    function add(command) {
        const key=canonical(command);
        if (actions.size>=width||actions.has(key)) return;
        actions.set(key,command);
        kinds.add(speedControl(view.request,command)?'speed':category(view.request,command,played));
    }
    add(played);
    for (const c of pool.slice(0,3)) add(c);
    for (const c of pool) {
        const kind=speedControl(view.request,c)?'speed':category(view.request,c,played);
        if (!kinds.has(kind)) add(c);
    }
    for (const c of pool) add(c);
    return [...actions.values()];
}

function allocate(settings) {
    let opening=0,middle=0,late=0;
    return (turn,isLate,signal)=>{
        const phase=isLate?'late':turn<=3?'opening':'middle';
        if (isLate) {
            if (late>=1) return null;
            late++;
        } else if (phase==='opening') {
            if (opening>=settings.opening) return null;
            opening++;
        } else {
            if (middle>=settings.middle||signal.score<(turn<7?4:3)) return null;
            middle++;
        }
        const deep=isLate||signal.knockouts>=2||signal.score>=5;
        return {phase,width:isLate?4:phase==='opening'?8:6,depth:isLate?6:deep?5:4,
            extra:phase==='middle'&&signal.uncertain?settings.extra:0,...signal};
    };
}

// use paired differences because both commands face the same reply and chance
function unresolved(rows) {
    const deltas=rows.map(r=>r.scores[1]-r.scores[0]);
    const mean=deltas.reduce((a,b)=>a+b,0)/rows.length;
    const error=Math.sqrt(deltas.reduce((sum,d)=>sum+(d-mean)**2,0)/(rows.length*(rows.length-1)));
    return error>0.01&&Math.abs(mean-0.05)<=error;
}

module.exports={signals,priorityActions,allocate,unresolved};
