'use strict';

const { verified } = require('./native');
const { freeze } = require('./matched_scale');
const { check } = require('./review_result');
const { regression } = require('./opponent_result');
const { strategicTrials, adaptive } = require('./review_match');
const { qualify } = require('./strategic_check');
const { load } = require('./champions');
const { opponents } = require('./decision_suite');
const { digest } = require('../tools/entity_trial');
const { hashFile } = require('../tools/tactical_teacher_smoke');

async function verify(trial) {
    if (!trial) throw Error('unknown strategy');
    const plan = await verified(trial.dir + '/plan.json');
    const { ctx: context, policy } = await load(trial.reference);
    const evidence = {};
    await qualify(context.id, policy, { ...trial.settings }, evidence);
    if (plan.champion !== policy.id || digest(plan.trial) !== digest(trial) ||
        plan.decisionCheck !== evidence.decisionCheck || plan.strategicValue !== evidence.strategicValue ||
        plan.files[0] !== await hashFile(require.resolve('./review_match'))) throw Error('inconsistent search evidence');
    const screen = await check(plan, 'screen');
    const confirmation = screen.advance ? await check(plan, 'confirm') : null;
    const field = {};
    let random = null;
    if (confirmation?.advance) {
        const previous = await verified(adaptive.dir + '/verified_result.json');
        if (digest(previous) !== policy.id) throw Error('incorrect random baseline');
        for (const name of opponents) field[name] = await check(plan, 'field', name);
        random = regression(field.random.score, previous.field.random.score);
    }
    const confirmed = Boolean(confirmation?.advance && !random.regressed &&
        opponents.every(name => field[name].valid));
    const report = { trial, incumbent: policy.id, protocol: digest(plan), screen, confirmation,
        field, random, confirmed, trainingEligible: false };
    await freeze(trial.dir + '/verified_result.json', report);
    return report;
}

if (require.main === module) verify(strategicTrials.find(trial => trial.name === process.argv[2]))
    .then(report => console.log({ screen: report.screen.score.score, confirmation: report.confirmation?.score,
        confirmed: report.confirmed, random: report.random }))
    .catch(error => { console.error(error); process.exitCode = 1; });
module.exports = { verify };
