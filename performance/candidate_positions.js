'use strict';

const { load, player } = require('./champions');
const { schedule } = require('./strategic_positions');
const { stage } = require('./opponent_games');
const { candidates } = require('./decision_audit');
const { canonical } = require('./expanded_actions');
const { endgame } = require('./reply_mix');
const { freeze } = require('./matched_scale');
const { inferenceSeed } = require('../tools/counterfactual_rollout');
const { digest } = require('../tools/entity_trial');
const { hashFile } = require('../tools/tactical_teacher_smoke');

const directory = 'models/diagnostics/run_0595_candidate_positions';
const draws = Array.from({ length: 1000 }, (_, index) => ({
    ...schedule(index), seed: 1310000000 + index * 100
}));

async function collect(context, draw, check) {
    const { seed, lane, opponent, side } = draw;
    const agent = await player(context, lane, inferenceSeed(seed, 0, 5), check);
    let rival;
    try {
        const decisions = [];
        const searches = new Map();
        for (const runner of agent.runners) {
            const matched = runner.matched.bind(runner);
            runner.matched = async (world, position, ...args) => {
                const result = await matched(world, position, ...args);
                const commands = searches.get(position.view) ?? new Set();
                for (const command of position.commands) commands.add(canonical(command));
                searches.set(position.view, commands);
                return result;
            };
        }
        agent.config.inspect = (view, record) => {
            const message = agent.config.actionMessage;
            if (view.phase !== 'move' || message.options.length < 2) return;
            const phase = endgame(view) ? 'late' : view.turn <= 3 ? 'opening' : 'middle';
            decisions.push({ view, record, message, phase });
        };
        rival = opponent === 'champion'
            ? await player(context, lane, inferenceSeed(seed, 0, 6), check)
            : await require('./forecast_player').start(context.ctx.parents[lane], opponent, context.ctx.data);
        const game = await agent.game(0, null, 'native', seed, side, 'historical', rival);
        const preferred = decisions.filter(decision => decision.phase === draw.phase);
        const choices = preferred.length ? preferred : decisions;
        if (!choices.length) throw Error('no simultaneous move choices');
        const { view, record, message, phase } = choices[inferenceSeed(seed, 0, 7) % choices.length];
        const proposals = candidates(view, record, message, context.ctx);
        const played = record.detail.played;
        const commands = new Map([[canonical(played), played]]);
        for (const command of [...proposals.commands, ...proposals.pool.map(option => option.command), ...proposals.native]) {
            if (!commands.has(canonical(command))) commands.set(canonical(command), command);
        }
        if (commands.size < 2) throw Error('no alternatives');
        return { view, record, phase, ...proposals, commands: [...commands.values()].slice(0, 16),
            searched: [...(searches.get(view) ?? [])], outcome: (game.result.reward + 1) / 2,
            trace: decisions.map(decision => decision.record) };
    } finally {
        await Promise.all([agent.close(), rival?.close()]);
    }
}

async function main(count) {
    if (!Number.isInteger(count) || count < 1 || count > draws.length) throw Error('invalid position count');
    const context = await load('run_0591');
    const champion = context.policy.id;
    const collectionId = digest([context.ctx.id, champion, draws, await hashFile(__filename)]);
    const rows = await stage(directory, collectionId, draws.slice(0, count), (draw, check) => collect(context, draw, check));
    const report = { collectionId, champion, context: context.ctx.id, count,
        searched: rows.filter(row => row.result.searched.length).length };
    await freeze(directory + '/report_' + count + '.json', report);
    console.log(report);
}

if (require.main === module) main(Number(process.argv[2] ?? 1000)).catch(error => {
    console.error(error);
    process.exitCode = 1;
});
module.exports = { directory, draws, collect };
