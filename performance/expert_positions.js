'use strict';

const { player } = require('./champions');
const { start } = require('./forecast_player');
const { candidates } = require('./decision_audit');
const { endgame } = require('./reply_mix');
const { canonical } = require('./expanded_actions');
const { schedule } = require('./strategic_positions');
const { inferenceSeed } = require('../tools/counterfactual_rollout');
const { digest } = require('../tools/entity_trial');

function assignment(index, base) {
    const { lane, side, opponent, phase } = schedule(index);
    return { lane, side, opponent, phase, seed: base + index * 100 };
}

function selectPosition(context, moves, draw) {
    const preferred = moves.filter(move => move.phase === draw.phase);
    const pool = preferred.length ? preferred : moves;
    if (!pool.length) return null;
    const { view, record, message, phase } = pool[inferenceSeed(draw.seed, 0, 7) % pool.length];
    return describe(context, draw.lane, view, record, message, phase);
}

function describe(context, lane, view, record, message, phase) {
    const options = phase === 'switch' ? { commands: [], pool: [], native: message.options.map(choice => choice.command) }
        : candidates(view, record, message, context.ctx);
    const played = record.detail.played;
    const available = new Map();
    for (const command of [played, ...options.commands, ...options.pool.map(option => option.command), ...options.native]) {
        if (!available.has(canonical(command))) available.set(canonical(command), command);
    }
    const commands = [...available.values()].slice(0, 16);
    if (commands.length < 2) return null;
    if (commands.some(command => !options.native.includes(command))) throw Error('nonlegal command');
    const actions = commands.map(command => {
        const { action, action2 } = message.options.find(option => option.command === command);
        return [action, action2 < 0 ? -1 : action2 + 14];
    });
    return { lane, phase, view, commands, actions, played };
}

async function collect(context, draw, check, sample) {
    const { lane, seed, side, opponent } = draw;
    const agent = await player(context, lane, inferenceSeed(seed, 0, 5), check, true);
    let rival;
    try {
        const moves = [];
        agent.config.inspect = (view, record) => {
            const message = agent.config.actionMessage;
            if (message.options.length < 2) return;
            if (view.phase !== 'move') {
                if (sample && view.phase === 'switch') moves.push({ view, record, message, phase: 'switch' });
                return;
            }
            const phase = endgame(view) ? 'late' : view.turn <= 3 ? 'opening' : 'middle';
            moves.push({ view, record, message, phase });
        };
        rival = opponent === 'champion' ? await player(context, lane, inferenceSeed(seed, 0, 6), check, true)
            : await start(context.ctx.parents[lane], opponent, context.ctx.data);
        const game = await agent.game(0, null, 'native', seed, side, 'historical', rival);
        for (const record of agent.records.concat(rival.records ?? [])) {
            if ([record.reason, record.review?.reason].some(reason => reason?.includes('deadline')))
                throw Error('timed decision during fixed work collection');
        }
        const position = sample ? sample(moves, draw) : selectPosition(context, moves, draw);
        const roster = moves[0]?.view.request.side.pokemon.map(member => member.details.split(',')[0]).sort();
        return { position, roster: roster ? digest(roster) : null, disclosures: game.choice_rejections.length,
            outcome: (game.result.reward + 1) / 2 };
    } finally {
        await Promise.all([agent.close(), rival?.close()]);
    }
}

module.exports = { assignment, selectPosition, collect, describe };
