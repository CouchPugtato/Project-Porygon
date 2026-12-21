'use strict';

const {compare}=require('./preference_model');
const {actionInput}=require('./preference_features');
const {canonical}=require('./expanded_actions');

function advice(model,view,options,ranked,reference) {
    const alternative=ranked.find(i=>i!==reference && i<2 &&
        canonical(options.commands[i])!==canonical(options.commands[reference]));
    if (alternative===undefined) return null;
    const actions=[reference,alternative].map(i=>actionInput(view,options.commands[i],options.x[i]));
    return {...compare(model,{actions}),alternative};
}

function blend(decision,ids,advice) {
    if (!advice?.override || decision.choice!==0 || decision.n<3) return decision.choice;
    const i=ids.indexOf(advice.alternative);
    if (i<=0) return decision.choice;
    const simulated=decision.means[i]-decision.means[0];
    // limit the influence of the learned gap on a close simulation
    const learned=Math.min(0.15,advice.gap-advice.spread);
    return simulated>=-0.025 && 0.6*simulated+0.4*learned>0.025?i:0;
}

module.exports={advice,blend};

