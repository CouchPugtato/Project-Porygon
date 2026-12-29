'use strict';

const { Battle, Dex } = require('../external/pokemon-showdown/dist/sim');
const { battleSeeds } = require('../tools/tactical_teacher_smoke');
const { digest } = require('../tools/entity_trial');

function rosterId(pokemon) {
    return digest(pokemon.map(member => Dex.species.get(member.species ?? member.details.split(',')[0]).baseSpecies).sort());
}

function initialTeams(seed, side) {
    const seeds = battleSeeds(seed, side, true);
    const battle = new Battle({ formatid: 'gen9randomdoublesbattle', seed: seeds.battle });
    try {
        for (const [index, playerSeed] of seeds.players.entries())
            battle.setPlayer('p' + (index + 1), { name: 'player' + index, seed: playerSeed });
        return battle.sides.map(team => team.pokemon.map(member => {
            const { species, moves, level, item, ability, teraType, gender, evs, ivs, nature } = member.set;
            return { species, moves, level, item, ability, teraType, gender, evs, ivs, nature, stats: member.storedStats };
        }));
    } finally {
        battle.destroy();
    }
}

function trajectory(moves, limit = 9) {
    const turns = new Map();
    for (const move of moves) {
        if (move.phase !== 'switch') turns.set(move.view.turn, move);
    }
    const available = [...turns.values()];
    const count = Math.min(limit, available.length);
    return Array.from({ length: count }, (_, index) => {
        const { view, phase, message, record } = available[Math.round(index * (available.length - 1) / Math.max(1, count - 1))];
        const played = record.detail.played;
        const choice = message.options.find(option => option.command === played);
        if (!choice) throw Error('unrecognized selected command');
        return { view, phase, played, action: choice.action, action2: choice.action2 < 0 ? -1 : choice.action2 + 14 };
    });
}

module.exports = { rosterId, initialTeams, trajectory };
