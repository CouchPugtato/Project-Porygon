'use strict';

const {compare}=require('./preference_model');

const modes=['current','calibrated','adaptive','learned','combined'];
const sigmoid=x=>1/(1+Math.exp(-x));
const clamp=(x,lo,hi)=>Math.min(hi,Math.max(lo,x));

function calibrate(model,validation) {
    const samples=validation.map(r=>({...compare(model,r),kind:r.kind,win:r.label.repeat>0}));
    const loss=k=>samples.reduce((s,r)=>s+(sigmoid(k*r.gap)-Number(r.win))**2,0)/samples.length;
    const scale=[1,2,4,6,8,10,12,16].sort((a,b)=>loss(a)-loss(b))[0];
    const groups=Object.groupBy(samples,r=>r.kind);
    const limits={};
    for (const [kind,rows] of Object.entries(groups)) {
        // shrink category errors toward the pooled calibration
        const residual=rows.reduce((s,r)=>s+sigmoid(scale*Math.abs(r.gap))-Number((r.gap>0)===r.win),0);
        limits[kind]=clamp(0.59+residual/(rows.length+40),0.55,0.68);
    }
    return {scale,limits,brier:loss(scale)};
}

function policy(mode,calibration) {
    if (!modes.includes(mode)) throw Error('unknown advice policy');
    const calibrated=mode==='calibrated'||mode==='combined';
    const learned=mode==='learned'||mode==='combined';
    const adaptive=mode==='adaptive'||mode==='combined';
    function assess(r) {
        const lower=r.gap-r.spread;
        const confidence=sigmoid(calibration.scale*lower);
        const limit=(calibration.limits[r.kind]??0.59)-(learned?0.025:0);
        const override=calibrated?confidence>=limit:learned?r.gap>0.035+0.75*r.spread:r.override;
        const priority=calibrated?confidence-limit:learned?r.gap-0.75*r.spread:lower;
        return {...r,override,priority,confidence,limit:calibrated?limit:null,
            normalized:Math.tanh(calibration.scale*lower/2)*0.35};
    }
    function extend(tip,rows,ids) {
        if (!adaptive || !tip?.override) return false;
        const i=ids.indexOf(tip.alternative);
        if (i<1) return false;
        const gaps=rows.map(r=>r.scores[i]-r.scores[0]);
        const avg=gaps.reduce((s,x)=>s+x,0)/gaps.length;
        const error=Math.sqrt(gaps.reduce((s,x)=>s+(x-avg)**2,0)/(gaps.length*(gaps.length-1)));
        return tip.confidence>=0.55 && Math.abs(avg+0.025)<0.025+1.5*error && error>0.01;
    }
    function choose(decision,ids,tip,original) {
        if (!tip?.override || decision.n<3 || (!learned&&!calibrated)) return original;
        const i=ids.indexOf(tip.alternative);
        if (i<=0 || decision.choice!==0) return original;
        const simulation=decision.means[i]-decision.means[0];
        const weight=mode==='combined'?clamp(0.3+0.65*(tip.confidence-0.5)-tip.spread,0.25,0.6):learned?0.55:0.4;
        const value=calibrated?tip.normalized:tip.gap-tip.spread;
        const risk=learned && tip.confidence>0.65?0.055:0.025;
        return simulation>=-risk && (1-weight)*simulation+weight*Math.min(value,0.15)>0.025?i:0;
    }
    return {mode,assess,extend,choose,adaptive,learned};
}

function trace(record) {
    const tip=record.preference;
    if (!tip) return null;
    const accepted=record.detail.accepted;
    const i=record.simulated?.indexOf(record.proposed)??-1;
    const delta=i>0?record.estimate.means[i]-record.estimate.means[0]:null;
    let reason;
    if (accepted) reason='accepted';
    else if (['weak evidence','invalid branch','deadline'].includes(record.reason)) reason=record.reason;
    else if (!tip.override) reason=tip.gap<=0?'no advantage':tip.gap<=tip.spread?'uncertain':'threshold';
    else if (record.reason!=='rollout') reason=record.reason;
    else if (record.estimate.n<3) reason='low effective count';
    else if (record.estimate.choice!==0) reason='other simulation winner';
    else reason=delta< -0.025?'simulation deficit':'blend';
    return {phase:record.detail.phase,kind:tip.kind,gap:tip.gap,spread:tip.spread,confidence:tip.confidence,
        limit:tip.limit,cost:tip.cost,accepted,reason,delta,agreement:record.agreement,source:tip.source,
        proposed:record.proposed,played:record.detail.played,tactical:record.tactical};
}
module.exports={calibrate,policy,trace,modes};

