'use strict';

const {verified}=require('./native');
const {file,partition,evidence}=require('./contrast_data');
const {assess}=require('./preference_data');
const {digest}=require('../tools/entity_trial');

const categories=['attack','switch','targeting','protection','support','tera'];
const mean=xs=>xs.reduce((n,v)=>n+v,0)/xs.length;
const fraction=(rows,f)=>rows.filter(f).length/rows.length;
const coin=(key,salt)=>parseInt(digest([salt,key]).slice(0,8),16)%2;

function orient(row,flip) {
    const order=flip?[1,0]:[0,1];
    const sign=flip?-1:1;
    // only action vectors enter the scorer
    const actions=order.map(i=>row.actions[i]);
    const {first,repeat,audit}=row.label;
    return {actions,key:row.key,kind:row.kind,challenge:row.challenge,same:row.same,
        uncertainty:row.uncertainty,teacher:sign*-1,proposal:sign,forecast:Math.sign(-row.cost)*sign,
        label:{first:first*sign,repeat:repeat*sign,audit:audit*sign,confirmed:true}};
}

function checkRow(row,seen) {
    if (seen.teams.has(row.team)||seen.keys.has(row.key)) throw Error('team or decision leakage');
    seen.teams.add(row.team);
    seen.keys.add(row.key);
    if (!categories.includes(row.kind)||row.commands.length!==2||row.commands[0]===row.commands[1]||
        row.actions.length!==2||row.actions.some(x=>x.length!==62||!x.every(Number.isFinite))||
        !Number.isFinite(row.cost)||!row.label.confirmed||digest(assess(row.groups))!==digest(row.label)||
        row.uncertainty!==evidence(row.groups.slice(1,3).flat()).se) throw Error('invalid paired evidence');
    for (const group of row.groups) for (const trial of group) {
        if (seen.seeds.has(trial.seed)) throw Error('shared continuation seed');
        seen.seeds.add(trial.seed);
    }
}

async function load(split,registry) {
    const original=split==='fit';
    const previous=original?await verified('models/diagnostics/run_0566_contrast_scale/report.json'):null;
    const rows=[];
    for (let i=0;i<3;i++) {
        const {path,goal,seed}=original?{path:file('fit',i),goal:i===2?166:167,seed:565000000+10000*i}:partition(split,i);
        const state=await verified(path);
        const hash=digest(state);
        if (state.id!==digest([state.source,split,i]) || state.seed!==seed || state.rows.length!==goal ||
            original && hash!==previous.sources[i]) throw Error('wrong source for '+split);
        if (!original) {
            registry.source??=state.source;
            if (state.source!==registry.source) throw Error('different collection protocols');
        }
        registry.hashes.push(hash);
        for (const row of state.rows) {
            checkRow(row,registry);
            const example=orient(row,coin(row.key,'order567'));
            rows.push({...example,lane:i});
        }
    }
    return rows;
}

function registry() {
    return {teams:new Set(),keys:new Set(),seeds:new Set(),hashes:[]};
}

function describe(rows) {
    const counts=Object.fromEntries(categories.map(k=>[k,rows.filter(r=>r.kind===k).length]));
    return {n:rows.length,counts,challenge:fraction(rows,r=>r.challenge),agreement:fraction(rows,r=>r.same),
        proposal:fraction(rows,r=>r.proposal*r.label.repeat>0),second:fraction(rows,r=>r.label.repeat>0)};
}

function match(a,b) {
    const variation=categories.reduce((t,k)=>t+Math.abs(a.counts[k]/a.n-b.counts[k]/b.n),0)/2;
    const largestGap=Math.max(...['challenge','agreement','proposal'].map(k=>Math.abs(a[k]-b[k])));
    const passed=variation<=0.20 && largestGap<=0.15 && Math.abs(b.second-0.5)<=0.15 &&
        categories.every(k=>a.counts[k]>0&&b.counts[k]>=3);
    return {variation,largestGap,passed};
}

function nested(rows) {
    // equal proportions across lanes and categories without using outcomes
    const groups=Object.groupBy(rows,r=>r.lane+'/'+r.kind);
    const ranked=Object.values(groups).flatMap(list=>list.sort((a,b)=>a.key.localeCompare(b.key))
        .map((row,i)=>({row,quantile:(i+0.5)/list.length})));
    return ranked.sort((a,b)=>a.quantile-b.quantile||a.row.key.localeCompare(b.row.key)).map(x=>x.row);
}

module.exports={checkRow,categories,mean,coin,orient,load,registry,describe,match,nested};

