'use strict';

const {canonical}=require('./expanded_actions');
const {category}=require('./interventions');
const {decide}=require('./defense');
const {responses}=require('./strategy_leaf');

function defensiveOption(msg,decision,rows) {
    const base=decision?.index??-1;
    if (!rows.length||Math.max(...decision.ko)<0.25) return base;
    const best=Math.max(...rows.map(r=>r.rank));
    const safe=rows.filter(r=>r.index>=0&&r.rank>=best-0.04&&msg.options[r.index].command.includes('switch '));
    return safe.sort((a,b)=>b.rank-a.rank)[0]?.index??base;
}

function teraOption(msg,base) {
    const chosen=canonical(base<0?msg.command:msg.options[base].command);
    if (chosen.includes('terastallize')) return base;
    const index=msg.options.findIndex(o=>o.command.includes('terastallize')&&
        canonical(o.command).replace(' terastallize','')===chosen);
    return index<0?base:index;
}

// only the sampled opponents own observation enters the reply policy
function reply(index,seed) {
    if (index%4!==2) return responses(index);
    return (board,request,msg,data)=>{
        let rows=[];
        const decision=decide(board,request,msg,{...data,record:r=>{rows=r;}},'defense');
        if (!decision) return -1;
        const base=defensiveOption(msg,decision,rows);
        return seed%10===0?teraOption(msg,base):base;
    };
}

function diverse(view,options,played,width) {
    const pool=[...options.commands,...(options.proposal?.screened??[])];
    const actions=new Map([[canonical(played),played]]);
    const kinds=new Set([category(view.request,played)]);
    const add=command=>{
        const key=canonical(command);
        if (actions.size<width&&!actions.has(key)) actions.set(key,command);
    };
    for (const command of pool.slice(0,3)) add(command);
    for (const command of pool) {
        const kind=category(view.request,command,played);
        if (!kinds.has(kind)) {add(command);kinds.add(kind);}
    }
    for (const command of pool) add(command);
    return [...actions.values()];
}

function endgame(view) {
    const alive=view.request.side.pokemon.filter(p=>!p.condition.endsWith('fnt')).length;
    const down=new Set();
    for (const line of view.log) {
        const [,event,who]=line.split('|');
        if (event!=='faint'||who.startsWith(view.side)) continue;
        down.add(who.slice(5));
    }
    return alive<=2||down.size>=4;
}

module.exports={defensiveOption,teraOption,reply,diverse,endgame};
