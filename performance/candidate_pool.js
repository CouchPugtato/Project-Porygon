'use strict';

const { Dex } = require('../external/pokemon-showdown/dist/sim');
const { canonical } = require('./expanded_actions');
const { rankPairs } = require('./tactical_pairs');
const { actionScores } = require('./reply_model');
const { profile } = require('./opponent_policy');

function describePair(row, request, logProbability, history) {
    const parts = canonical(row.command).split(/,\s*/);
    const moves = parts.map((part, slot) => {
        const [kind, index] = part.split(' ');
        return kind === 'move' ? Dex.moves.get(request.active[slot]?.moves[index - 1]?.id) : null;
    });
    const [left, right] = row.actions.map(action => action.features);
    const total = index => left[index] + right[index];
    const damage = Math.min(3, total(0) + total(1));
    const saved = total(2) - total(3);
    const friendly = left[6] * (1 - right[7]) + right[6] * (1 - left[7]);
    const focus = Number(left[0] * right[0] + left[1] * right[1] > 0);
    const setup = moves.reduce((count, move) => count + Number(Boolean(move?.boosts && move.target === 'self' ||
        ['tailwind', 'trickroom', 'raindance', 'sunnyday'].includes(move?.id))), 0);
    const secondary = moves.reduce((sum, move) => sum + (move?.secondaries ?? [])
        .reduce((chance, effect) => chance + (effect.chance ?? 100) / 100, 0), 0);
    const guarded = left[7] * left[2] + right[7] * right[2];
    const protectedAttack = (left[7] + left[8]) * (right[0] + right[1]) +
        (right[7] + right[8]) * (left[0] + left[1]);
    const combination = Math.min(2, protectedAttack + total(11) * damage) - friendly - left[7] * right[7];
    const defensive = (history.guard + history.swaps) / (history.moves + 5);
    const spread = Number(moves.some(move => move?.target?.startsWith('allAdjacent')));
    const strategic = saved + 0.55 * guarded + 0.8 * total(5) + 0.35 * setup - Number(row.exposed) -
        0.15 * total(10) + 0.2 * damage - friendly;
    const opponent = defensive * (setup + spread - focus) + history.spread / (history.moves + 5) * guarded;
    const vector = [Math.max(-4, logProbability / 8), row.score, row.knocked, Number(row.exposed), damage,
        total(4), total(5), friendly, total(7), total(8), total(9), total(10), total(11), saved, total(3),
        focus, setup, secondary, guarded, spread, combination, strategic, opponent];
    const family = parts.map(part => part.split(' ').slice(0, 2).join(' ')).join(',');
    return { command: row.command, vector, tactical: row.score, strategic, partner: combination + 0.5 * row.score,
        opponent: opponent + 0.4 * row.score, kind: row.kind, family };
}

async function proposals(view, options, scorer, models) {
    const logProbability = new Map(options.map(option => [option.command, option.logp]));
    const pairs = await rankPairs(view, [...logProbability.keys()], scorer, true);
    const history = profile(view);
    const rows = pairs.map(row => describePair(row, view.request, logProbability.get(row.command), history));
    if (!rows.length || !models) return rows;
    const vectors = rows.map(row => row.vector);
    const neural = actionScores(vectors, models.neural);
    const counterfactual = actionScores(vectors, models.counterfactual);
    for (const [index, row] of rows.entries()) {
        row.neural = neural[index];
        row.counterfactual = counterfactual[index];
        row.hybrid = 0.5 * row.neural + 0.5 * row.counterfactual + 0.2 * row.tactical + 0.15 * row.strategic;
        row.uncertainty = Math.abs(row.neural - row.counterfactual) + 0.25 * row.hybrid;
    }
    return rows;
}

function shortlist(position, rows, strategy, width) {
    if (!Number.isInteger(width) || width < 2 || width > 64) throw Error('invalid candidate width');
    if (!rows.length || strategy === 'original') return position.commands.slice(0, width);
    const selected = new Map();
    const add = command => {
        if (selected.size < width && !selected.has(canonical(command))) selected.set(canonical(command), command);
    };
    const rank = key => {
        if (!rows.every(row => Number.isFinite(row[key]))) throw Error('unavailable candidate ranking');
        return rows.slice().sort((left, right) => right[key] - left[key]);
    };
    add(position.commands[0]);
    const diverse = ['diverse', 'hybrid', 'explore'].includes(strategy);
    const ranked = rank(strategy === 'diverse' ? 'tactical' : strategy === 'explore' ? 'hybrid' : strategy);
    if (strategy === 'explore') {
        for (const row of rank('uncertainty').slice(0, Math.max(1, Math.floor(width / 5)))) add(row.command);
    }
    if (diverse) {
        const kinds = new Set(), families = new Set();
        for (const row of ranked) {
            if (kinds.has(row.kind) || families.has(row.family)) continue;
            add(row.command);
            kinds.add(row.kind);
            families.add(row.family);
            if (selected.size >= Math.ceil(width / 2)) break;
        }
        for (const row of ranked) {
            if (!families.has(row.family)) add(row.command);
            families.add(row.family);
            if (selected.size >= Math.ceil(width * 0.75)) break;
        }
    }
    for (const row of ranked) add(row.command);
    return [...selected.values()];
}

function candidateWidth(rows) {
    const maximum = Math.max(...rows.map(row => row.hybrid));
    const competitive = rows.filter(row => row.hybrid > maximum - 0.35).length;
    if (competitive <= 3) return 4;
    if (competitive <= 8) return 8;
    return competitive <= 16 ? 16 : 32;
}

module.exports = { proposals, shortlist, candidateWidth };
