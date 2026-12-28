'use strict';

const { load } = require('./champions');
const { verified } = require('./native');
const { stage } = require('./opponent_games');
const { freeze } = require('./matched_scale');
const { sampleWorlds } = require('./strategic_audit');
const { project, unpack } = require('./ceiling_state');
const { semantic } = require('./opponent_policy');
const { reply } = require('./reply_mix');
const { Branches } = require('./live_search');
const { InvalidBranch } = require('./rollout_pair');
const { Unsupported } = require('./observed_board');
const { restorePosition } = require('../tools/position_simulator');
const { digest } = require('../tools/entity_trial');
const { inferenceSeed } = require('../tools/counterfactual_rollout');
const { hashFile } = require('../tools/tactical_teacher_smoke');
const positions = require('./ceiling_positions');

const directory = 'scratch/run_0600_ceiling_replies';

function meaning(position, side, command) {
    const battle = restorePosition(position, { mode: 'sample', seed: [1, 2, 3, 4] });
    try {
        return semantic(battle.getSide(side).foe.activeRequest, command);
    } finally { battle.destroy(); }
}

async function score(context, source, draw, check) {
    const saved = await verified(positions.directory + '/' + draw.i + '.json');
    if (saved.id !== source || digest(saved.draw) !== digest(draw)) throw Error('incorrect reply source');
    const sample = saved.result;
    const { view, commands } = sample;
    const runner = new Branches(context.ctx.parents[draw.lane], context.ctx.data);
    runner.horizon = 1;
    try {
        const truth = unpack(sample);
        const worlds = sampleWorlds(context.policy.pool, view, draw.seed, 0);
        const panel = project(view, worlds.slice(0, 4), truth, draw.seed, 'public');
        const predictions = [];
        for (const [index, world] of panel.entries()) {
            await check();
            const seed = inferenceSeed(draw.seed, index, 25);
            runner.response = reply(index, seed);
            const result = await runner.branch(world.position, view.side, commands[0], seed);
            predictions.push(meaning(world.position, view.side, result.reply));
        }
        const actual = meaning(sample.snapshot, view.side, sample.response);
        return { covered: predictions.includes(actual), match: predictions.filter(value => value === actual).length / panel.length };
    } catch (error) {
        if (!(error instanceof InvalidBranch || error instanceof Unsupported)) throw error;
        return { invalid: error.message };
    } finally { await runner.close(); }
}

async function main(count) {
    if (!Number.isInteger(count) || count <= 0 || count > positions.draws.length) throw Error('incorrect sample size');
    const context = await load('run_0591');
    const source = await positions.identity(context);
    const identity = digest([source, await hashFile(__filename), await hashFile(require.resolve('./opponent_policy'))]);
    const rows = await stage(directory, identity, positions.draws.slice(0, count),
        (draw, check) => score(context, source, draw, check));
    const valid = rows.filter(row => !row.result.invalid);
    const report = { scope: positions.scope, trainingEligible: false, source, identity, count, valid: valid.length,
        covered: valid.filter(row => row.result.covered).length, matches: valid.reduce((sum, row) => sum + row.result.match, 0) };
    await freeze(directory + '/report_' + count + '.json', report);
    console.log(report);
}

if (require.main === module) main(Number(process.argv[2] ?? 2000)).catch(error => {
    console.error(error); process.exitCode = 1;
});
module.exports = { directory, meaning };
