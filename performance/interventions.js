'use strict';

const {Dex}=require('../external/pokemon-showdown/dist/sim');
const {canonical}=require('./expanded_actions');
const {encoder}=require('./preference_features');

const profiles={
    shortlist:{limit:5,threshold:0.055},
    early:{limit:16,threshold:0.055},
    agreement:{limit:16,threshold:0.055,agreement:true},
    generated:{limit:18,threshold:0.055,agreement:true},
    conservative:{limit:18,threshold:0.10,agreement:true,adaptive:true},
    moderate:{limit:18,threshold:0.055,agreement:true,adaptive:true},
    aggressive:{limit:18,threshold:0.025,agreement:true,adaptive:true}
};
const guards=new Set(['protect','detect','spikyshield','banefulbunker','burningbulwark','silktrap','kingsshield']);
const penalty={tera:0.035,switch:0.025,protection:0.02,support:0.015,targeting:0,attack:0};

function category(request,command,base) {
    const cmd=canonical(command);
    const moves=cmd.split(/,\s*/).map((part,i)=>{
        const [kind,n]=part.split(' ');
        if (kind==='move') return Dex.moves.get(request.active?.[i]?.moves[n-1]?.id??'');
    });
    if (cmd.includes('terastallize')) return 'tera';
    if (cmd.includes('switch')) return 'switch';
    const strip=c=>canonical(c).replace(/(move \d+) -?\d+/g,'$1');
    if (base && cmd!==canonical(base) && strip(cmd)===strip(base)) return 'targeting';
    if (moves.some(m=>guards.has(m?.id))) return 'protection';
    if (moves.some(m=>m?.category==='Status')) return 'support';
    return 'attack';
}

function attribution(view,teacher,raw,played,record) {
    const us=view.request.side.pokemon.filter(p=>!p.condition.endsWith('fnt')).length;
    const them=6-view.log.filter(line=>line.startsWith('|faint|')&&!line.startsWith('|faint|'+view.side)).length;
    const phase=Math.min(us,them)<=2?'late':view.turn<=3?'opening':'middle';
    const reference=record.tactical??teacher;
    return {phase,us,them,forced:view.phase==='switch',teacher,raw,played,
        category:category(view.request,played,reference),agreement:teacher===raw,
        accepted:played===record.proposed,recommended:!!record.preference?.override};
}

const bucket=gap=>gap<0.05?0:gap<0.1?1:gap<0.2?2:3;

function calibrate(rows) {
    const bins=Array.from({length:4},()=>({n:0,wins:0}));
    for (const {gap,spread,first} of rows) {
        if (!first || gap<=spread) continue;
        const bin=bins[bucket(gap-spread)];
        bin.n++;
        bin.wins+=Number(first>0);
    }
    return bins.map(b=>({...b,probability:(b.wins+5)/(b.n+10)}));
}

function prepare(view,config,agreement) {
    const {compare}=require('./preference_model');
    const profile=profiles[config.integration];
    return (ranked,picks,forecast)=>{
        const encode=encoder(view);
        const pool=[...picks];
        const vector=row=>encode(row.command,row.x);
        const gap=(a,b)=>compare(config.preference,{actions:[a,b]});
        const value=r=>r.gap-r.spread;
        const best=(a,b)=>value(b)-value(a);
        if (profile.limit>16) {
            // same neutral forecast for the cheap proposal pass
            const neutral=row=>encode(row.command,[...row.x,0]);
            const anchor=neutral(ranked[0]);
            const outside=ranked.filter(r=>!picks.has(r)).map(row=>({row,...gap(anchor,neutral(row))}));
            for (const {row} of outside.sort(best).slice(0,2)) {
                row.score=forecast(row);
                if (!Number.isFinite(row.score)) throw Error('invalid proposal forecast');
                row.x.push(row.score);
                pool.push(row);
            }
        }
        return chosen=>{
            const base=agreement?chosen[0]:chosen.reduce((a,b)=>b.score>a.score?b:a,chosen[1]);
            const a=vector(base);
            const candidates=profile.limit===5?chosen:pool;
            const suggestions=candidates.filter(r=>canonical(r.command)!==canonical(base.command)).map(row=>{
                const prediction=gap(a,vector(row));
                const kind=category(view.request,row.command,base.command);
                const confidence=config.calibration[bucket(value(prediction))].probability;
                const cost=Math.max(0,base.score-row.score);
                const threshold=profile.threshold+(profile.adaptive?
                    penalty[kind]+0.2*cost+0.1*(0.65-confidence)+0.01*Number(agreement):0);
                const proposal={...prediction,row,kind,confidence,cost,threshold,
                    override:(prediction.override || profile.threshold<0.05 && prediction.gap>2*prediction.spread) && value(prediction)>threshold};
                return config.advice?config.advice.assess(proposal):proposal;
            }).sort((a,b)=>Number(b.override)-Number(a.override)||
                (config.advice?b.priority-a.priority:best(a,b)));
            const tip=suggestions[0];
            if (!tip) return;
            const {row,...signal}=tip;
            const source=chosen.includes(row)?'shortlist':picks.has(row)?'early':'generated';
            const shortlist=chosen.map(r=>r.command);
            const screened=[...picks].map(r=>r.command);
            if (!chosen.includes(row)) chosen.push(row);
            return {...signal,source,shortlist,screened,alternative:chosen.indexOf(row),
                count:candidates.length,adaptive:!!profile.adaptive};
        };
    };
}

function integrate(decision,ids,tip,reference) {
    if (!tip?.override || decision.n<3 || ids[decision.choice]!==reference) return decision.choice;
    const i=ids.indexOf(tip.alternative);
    if (i<=0) return decision.choice;
    const simulation=decision.means[i]-decision.means[0];
    const weight=tip.adaptive?Math.max(0.15,Math.min(0.55,tip.confidence-0.25-tip.spread)):0.4;
    const learned=Math.min(0.15,tip.gap-tip.spread);
    const total=(1-weight)*simulation+weight*learned-(tip.adaptive?0.1*tip.cost:0);
    return simulation>=-0.025 && total>0.025?i:decision.choice;
}

module.exports={profiles,category,attribution,calibrate,prepare,integrate};
