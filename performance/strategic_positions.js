'use strict';

const { load, begin, player } = require('./champions');
const { start } = require('./live_search');
const { candidates } = require('./decision_audit');
const { endgame } = require('./reply_mix');
const { stage } = require('./opponent_games');
const { freeze } = require('./matched_scale');
const { digest } = require('../tools/entity_trial');
const { inferenceSeed } = require('../tools/counterfactual_rollout');
const { hashFile } = require('../tools/tactical_teacher_smoke');

const directory = 'models/diagnostics/run_0587_strategic_positions';
const modes = ['champion', 'defense', 'forecast', 'raw'];
const phases = ['opening', 'middle', 'late'];

function schedule(index) {
    return {
        i: index,
        lane: index % 3,
        side: Math.floor(index / 36) % 2,
        opponent: modes[Math.floor(index / 3) % modes.length],
        phase: phases[Math.floor(index / 12) % phases.length],
        seed: 930000000 + index * 100,
        split: index < 600 ? 'train' : index < 800 ? 'validation' : 'confirmation'
    };
}

function trackSearch(agent, config, decisions) {
    const receive = agent.receive.bind(agent);
    let message;
    agent.receive = async (...args) => {
        const response = await receive(...args);
        if (response.type === 'action') message = response;
        return response;
    };
    const searches = new Map();
    for (const runner of agent.runners) {
        const matched = runner.matched.bind(runner);
        runner.matched = async (world, position, ...args) => {
            const result = await matched(world, position, ...args);
            const history = searches.get(position.view) ?? [];
            history.push({ commands: position.commands, depth: runner.horizon, scores: result.scores,
                reply: result.reply, weight: world.weight, seed: result.seed });
            searches.set(position.view, history);
            return result;
        };
    }
    config.inspect = (view, record) => {
        if (view.phase === 'move' && message.options.length >= 2) {
            const phase = endgame(view) ? 'late' : view.turn <= 3 ? 'opening' : 'middle';
            decisions.push({ view, record, message, phase, searches: searches.get(view) ?? [] });
        }
    };
}

async function collect({ ctx: context, policy }, draw, check) {
    const { lane, seed, side, opponent } = draw;
    const config = { ...context.config, check };
    begin(config, policy, inferenceSeed(seed, 0, 5));
    const agent = await start(context.parents[lane], context.data, policy.pool, context.model, config);
    let rival;
    try {
        const decisions = [];
        trackSearch(agent, config, decisions);
        rival = opponent === 'champion'
            ? await player({ ctx: context, policy }, lane, inferenceSeed(seed, 0, 6), check)
            : await require('./forecast_player').start(context.parents[lane], opponent, context.data);
        const game = await agent.game(0, null, 'native', seed, side, 'historical', rival);
        const preferred = decisions.filter(decision => decision.phase === draw.phase);
        const choices = preferred.length ? preferred : decisions;
        if (!choices.length) throw Error('no simultaneous move choices');
        const { view, record, message, phase, searches } = choices[inferenceSeed(seed, 0, 7) % choices.length];
        const alternatives = candidates(view, record, message, context);
        if (alternatives.commands.length < 2) throw Error('no alternative action');
        return { view, record, phase, searches, ...alternatives, outcome: (game.result.reward + 1) / 2 };
    } finally {
        await Promise.all([agent.close(), rival?.close()]);
    }
}

async function main(count) {
    if (!Number.isInteger(count) || count < 1 || count > 1000) throw Error('invalid position count');
    const context = await load('run_0577');
    const draws = Array.from({ length: 1000 }, (_, index) => schedule(index));
    const collectionId = digest([context.ctx.id, context.policy.id, draws, await hashFile(__filename)]);
    const rows = await stage(directory, collectionId, draws.slice(0, count),
        (draw, check) => collect(context, draw, check));
    const counts = Object.fromEntries(phases.map(phase => [phase, rows.filter(row => row.result.phase === phase).length]));
    const report = { collectionId, counts, count, champion: context.policy.id, context: context.ctx.id,
        searched: rows.filter(row => row.result.searches.length).length };
    await freeze(directory + '/report_' + count + '.json', report);
    console.log(report);
}

if (require.main === module) main(Number(process.argv[2] ?? 1000)).catch(error => {
    console.error(error.stack.slice(0, 1100));
    process.exitCode = 1;
});
module.exports = { directory, schedule, collect };
