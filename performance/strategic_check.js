'use strict';

const { load } = require('./champions');
const { collect, schedule } = require('./strategic_positions');
const { sampleWorlds } = require('./strategic_audit');
const { broaden, StrategicLeaf, expand } = require('./strategic_search');
const { eligibility } = require('./endgame_matrix');
const { loadModel } = require('./strategic_fit');
const { stage } = require('./opponent_games');
const { verified } = require('./native');
const { freeze } = require('./matched_scale');
const { InvalidBranch } = require('./rollout_pair');
const { Branches } = require('./live_search');
const { Leaf } = require('./strategy_leaf');
const { reply } = require('./reply_mix');
const { estimate } = require('./rollout_report');
const { digest } = require('../tools/entity_trial');
const { hashFile } = require('../tools/tactical_teacher_smoke');
const { inferenceSeed } = require('../tools/counterfactual_rollout');

const directory = 'models/diagnostics/run_0590_strategic_check';
const variants = ['breadth', 'matchups', 'matrix'];

async function versions() {
    const modules = ['./strategic_search', './endgame_matrix', './strategic_audit', './strategic_positions',
        './strategic_check', './reply_mix'];
    return Promise.all(modules.map(name => hashFile(require.resolve(name))));
}

async function validateSearch(context, position, seed, model, check) {
    const { view, record, phase } = position;
    const parent = context.ctx.parents[position.lane];
    const runner = new Branches(parent, context.ctx.data);
    const baseline = new Leaf(parent, context.ctx.config.net);
    const learned = new StrategicLeaf(context.ctx.config.net, model);
    const incumbent = record.detail.played;
    const compact = Boolean(eligibility(view)?.compact);
    const decisions = {};
    try {
        await baseline.start();
        runner.record = { cacheHits: 0 };
        const worlds = sampleWorlds(context.policy.pool, view, seed, 10);
        for (const variant of variants) {
            if (variant === 'matrix' && !compact) continue;
            runner.leaf = variant === 'matchups' ? learned : baseline;
            const commands = variant === 'matrix' ? [...position.commands, ...position.native]
                : broaden(incumbent, position, record.simulated, phase === 'late' ? 5 : 6);
            try {
                decisions[variant] = await expand([runner], worlds, view, commands, seed,
                    performance.now() + 12000, check, variant === 'matrix');
            } catch (error) {
                if (!(error instanceof InvalidBranch)) throw error;
                decisions[variant] = { choice: incumbent, invalid: error.message };
            }
        }
        const commands = [...new Set([incumbent, ...Object.values(decisions).map(result => result.choice)])];
        const gains = [];
        if (commands.length > 1) {
            runner.horizon = Infinity;
            runner.extend = false;
            for (const panelIndex of [11, 12]) {
                const samples = sampleWorlds(context.policy.pool, view, seed, panelIndex);
                const panel = commands.map(() => 0);
                for (const [worldIndex, world] of samples.entries()) {
                    await check();
                    const rolloutSeed = inferenceSeed(seed, panelIndex * 8 + worldIndex, 15);
                    runner.response = reply(worldIndex + panelIndex, rolloutSeed);
                    const result = await runner.matched(world, { view, commands }, rolloutSeed);
                    result.scores.forEach((score, index) => panel[index] += world.weight * (score - result.scores[0]));
                }
                gains.push(panel);
            }
        }
        for (const result of Object.values(decisions)) {
            result.changed = result.choice !== incumbent;
            result.gains = result.changed ? gains.map(panel => panel[commands.indexOf(result.choice)]) : [0, 0];
            result.gain = (result.gains[0] + result.gains[1]) / 2;
        }
        return { decisions, compact, phase, reviewed: Boolean(record.review) };
    } catch (error) {
        if (!(error instanceof InvalidBranch)) throw error;
        return { phase, compact, invalid: error.message };
    } finally {
        await Promise.all([runner.close(), baseline.close()]);
    }
}

function summary(rows, variant) {
    const decisions = rows.map(row => row.result.decisions?.[variant]).filter(Boolean);
    const valid = decisions.filter(result => !result.invalid);
    const changes = valid.filter(result => result.changed);
    return { attempted: decisions.length, valid: valid.length, changed: changes.length,
        gain: estimate(changes.map(result => result.gain)), overall: estimate(valid.map(result => result.gain)),
        repeats: [0, 1].map(index => estimate(changes.map(result => result.gains[index]))),
        exhaustive: valid.filter(result => result.matrixResult?.exhaustive).length,
        sampledWins: valid.filter(result => result.matrixResult?.sampledWin >= 0).length };
}

async function main(count) {
    if (!Number.isInteger(count) || count < 1 || count > 240) throw Error('invalid holdout count');
    const context = await load('run_0577');
    const plan = { context: context.ctx.id, champion: context.policy.id, sources: await versions() };
    const model = await loadModel(context.ctx.id, context.policy.id, plan);
    const draws = Array.from({ length: count }, (_, index) => ({
        ...schedule(index), phase: Math.floor(index / 12) % 2 ? 'late' : 'middle',
        seed: 960000000 + 100 * index, split: 'independent'
    }));
    const source = await stage(directory + '/positions', digest([plan.context, plan.champion, plan.sources[3]]),
        draws, (draw, check) => collect(context, draw, check));
    const rows = await stage(directory + '/checks', digest(plan), draws, (draw, check) =>
        validateSearch(context, { ...source[draw.i].result, lane: draw.lane }, draw.seed, model, check));
    const results = Object.fromEntries(variants.map(variant => [variant, summary(rows, variant)]));
    const report = { plan, count, results, invalid: rows.filter(row => row.result.invalid).length };
    await freeze(directory + '/report_' + count + '.json', report);
    console.log(JSON.stringify(report.results));
}

async function qualify(context, baseline, settings, plan) {
    const report = await verified(directory + '/report_240.json');
    const currentSources = digest(await versions());
    const archived = digest(report) === '17cad8576b6b3396b95a26ac6b176a04126ee2caccf0e34bde6d8c760bf37fee' &&
        currentSources === require('./offline_search').compatibleSources;
    if (report.count !== 240 || report.invalid > 60 || report.plan.context !== context ||
        report.plan.champion !== baseline.id || (!archived && digest(report.plan.sources) !== currentSources))
        throw Error('missing independent decision evidence');
    const result = report.results[settings.strategy];
    if (!result?.valid || !result.changed || result.gain.value <= 0) throw Error('no positive decision signal');
    plan.decisionCheck = digest(report);
    if (settings.strategy === 'matchups') settings.valueModel = await loadModel(context, baseline.id, plan);
}

if (require.main === module) main(Number(process.argv[2] ?? 240)).catch(error => {
    console.error(error.stack.slice(0, 1200));
    process.exitCode = 1;
});
module.exports = { directory, variants, qualify, summary };
