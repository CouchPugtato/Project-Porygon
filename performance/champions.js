'use strict';

const { verified } = require('./native');
const { inputs } = require('./curve_live');
const { start } = require('./live_search');
const { reviewer } = require('./depth_review');
const { endgame } = require('./reply_mix');
const { digest } = require('../tools/entity_trial');
const { hashFile } = require('../tools/tactical_teacher_smoke');

const current = 'run_0577';
const previous = 'run_0563';
const resultHash = 'bb49988e49387f90e3954b2cb2f5886ef0c4fec28289cd9a696325d16309947b';
const directory = 'models/diagnostics/run_0577_adaptive_review';
const archived = '16c40e76cb417469d2bf354467081ccbd21089dd176d07d22edd1ea68b54af81';
// same policy with interrupted simulator games drained before worker shutdown
const drained = 'a8338469fcc0f5d0f60ae1ac7f08fdb26839133661d867bc64c41e876dcd717c';

function matches(context, audit) {
    return context === audit || (context === drained && audit === archived);
}

async function reference(context, name = current) {
    const source = context.manifest.source ?? context.manifest;
    if (name === previous) return { name, id: source.reference, pool: context.pool, settings: null };
    if (name !== current) throw Error('unknown reference policy');
    const report = await verified(directory + '/verified_result.json');
    const plan = await verified(directory + '/plan.json');
    if (
        digest(report) !== resultHash ||
        !report.confirmed ||
        !report.confirm.advance ||
        report.protocol !== digest(plan) ||
        report.incumbent !== source.reference ||
        report.audits.some((audit) => !matches(digest(source), audit.context))
    )
        throw Error('different champion evidence');
    // archived settings omit both optional search paths
    const depth = await hashFile(require.resolve('./depth_review'));
    if (
        depth !== '896aa5620d44b7d88fe64154df44c9b4313de6a9809edddf125de60fa907a96b' ||
        (await hashFile(require.resolve('./reply_mix'))) !== plan.replies
    )
        throw Error('unverified review implementation');
    return {
        name,
        id: resultHash,
        pool: { ...context.pool, rebuild: true },
        settings: Object.freeze(report.trial.settings),
    };
}

function begin(config, policy, seed) {
    config.seed = seed;
    config.reviewWorlds = null;
    if (!policy.settings) {
        delete config.endgame;
        delete config.review;
        delete config.audit;
        return;
    }
    config.endgame = endgame;
    config.review = reviewer(policy.pool, policy.settings);
    config.audit = (view, worlds) => {
        config.reviewWorlds = { view, worlds };
    };
}

async function load(name = current) {
    const context = await inputs(true);
    return { ctx: context, policy: await reference(context, name) };
}

async function player({ ctx: context, policy }, lane, seed, check) {
    const config = { ...context.config, check };
    begin(config, policy, seed);
    return start(context.parents[lane], context.data, policy.pool, context.model, config);
}

module.exports = { current, previous, reference, begin, load, player, matches, archived };
