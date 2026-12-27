'use strict';

const { verified } = require('./native');
const { freeze } = require('./matched_scale');
const { forecasts } = require('./review_match');
const { check } = require('./review_result');
const { opponents } = require('./decision_suite');
const { reference } = require('./champions');
const { inputs } = require('./curve_live');
const { loadForecast } = require('./opponent_review');
const { digest } = require('../tools/entity_trial');

// independent team pairs in the archived and fresh random benchmarks
function regression(challenger, incumbent) {
    const intervalRadius = (result) => (result.approximate95[1] - result.approximate95[0]) / 2;
    const delta = challenger.value - incumbent.value;
    const combinedRadius = Math.hypot(intervalRadius(challenger), intervalRadius(incumbent));
    return {
        delta,
        approximate95: [delta - combinedRadius, delta + combinedRadius],
        regressed: delta + combinedRadius < 0,
    };
}

async function verify(trial) {
    const context = await inputs(true);
    const baseline = await reference(context, trial.reference);
    const plan = await verified(trial.dir + '/plan.json');
    const expected = {};
    await loadForecast(context.id, baseline, expected);
    const originalForecast =
        digest(plan.forecast) === 'd1208b52e7a5056707aeb97a9139a0c223948522986f2023e7ef5bc911486bee' &&
        expected.forecast.implementation === '061f2ac2f8bbe15e418c84a873f86a985aa8abff948f6cb319e6d62a03fba513';
    if (
        digest(plan.trial) !== digest(trial) ||
        plan.champion !== baseline.id ||
        plan.forecast.fit !== expected.forecast.fit ||
        (!originalForecast && digest(plan.forecast) !== digest(expected.forecast))
    )
        throw Error('unexpected comparison');
    const screen = await check(plan, 'screen');
    const confirm = screen.advance ? await check(plan, 'confirm') : null;
    const field = {};
    let random = null;
    if (confirm?.advance) {
        for (const name of opponents) field[name] = await check(plan, 'field', name);
        const archived = await verified('models/diagnostics/run_0577_adaptive_review/verified_result.json');
        if (digest(archived) !== baseline.id) throw Error('incorrect incumbent');
        random = regression(field.random.score, archived.field.random.score);
    }
    const confirmed =
        !!confirm?.advance && Object.values(field).every((result) => result.valid) && !random.regressed;
    const result = {
        trial,
        protocol: digest(plan),
        incumbent: baseline.id,
        screen,
        confirm,
        field,
        random,
        confirmed,
        trainingEligible: false,
    };
    await freeze(trial.dir + '/verified_result.json', result);
    return result;
}
if (require.main === module) {
    const trial = forecasts.find((trial) => trial.name === process.argv[2]);
    verify(trial)
        .then((result) =>
            console.log({
                screen: result.screen.score.score,
                confirm: result.confirm?.score,
                random: result.random,
                confirmed: result.confirmed,
            })
        )
        .catch((failure) => {
            console.error(failure);
            process.exitCode = 1;
        });
}
module.exports = { verify, regression };
