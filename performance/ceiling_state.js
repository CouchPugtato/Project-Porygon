'use strict';

const { isDeepStrictEqual } = require('node:util');
const { Dex } = require('../external/pokemon-showdown/dist/sim');
const { PRNG } = require('../external/pokemon-showdown/dist/sim/prng');
const { observeBeliefs } = require('../tools/belief_state');
const { playerObservation, restorePosition, pendingSides } = require('../tools/position_simulator');
const { seedTuple } = require('../tools/counterfactual_rollout');
const { publicChanges, evidence, construct } = require('./observed_board');
const { InvalidBranch } = require('./rollout_pair');
const { canonical } = require('./expanded_actions');
const { scope } = require('./ceiling_positions');

const disclosures = { public: [], moves: ['moves'], equipment: ['item', 'ability'], stats: ['evs', 'ivs', 'nature'] };

function unpack(sample) {
    if (sample.scope !== scope || sample.trainingEligible !== false || sample.snapshot?.origin !== 'fixture')
        throw Error('expected private diagnostic fixture');
    const battle = restorePosition(sample.snapshot, { mode: 'sample', seed: [1, 2, 3, 4] });
    try {
        const { side } = sample.view;
        if (pendingSides(battle).length !== 2 || !isDeepStrictEqual(playerObservation(battle, side), sample.view))
            throw new InvalidBranch('request changed before acceptance');
        const opponent = battle.getSide(side).foe;
        const roster = new Map(opponent.pokemon.map(pokemon => [pokemon.fullname, {
            set: structuredClone(pokemon.set), speed: pokemon.storedStats.spe,
            stats: { ...pokemon.storedStats }, active: pokemon.isActive
        }]));
        if (roster.size !== 6) throw new InvalidBranch('ambiguous exact roster');
        return roster;
    } finally {
        battle.destroy();
    }
}

function disclose(sets, truth, mode) {
    const fields = disclosures[mode];
    if (!fields && mode !== 'bench') throw Error('unknown disclosure');
    const known = new Set(sets.map(entry => entry.key).filter(key => !key.includes(': Reserve ')));
    if ([...known].some(key => !truth.has(key))) throw new InvalidBranch('unresolved identity');
    const unseen = [...truth].filter(([key]) => !known.has(key)).map(([, entry]) => entry.set);
    return sets.map(({ key, set }) => {
        const result = structuredClone(set);
        if (known.has(key)) {
            for (const field of fields ?? []) result[field] = structuredClone(truth.get(key).set[field]);
        } else if (mode === 'bench') {
            return { key, set: structuredClone(unseen.shift()) };
        }
        return { key, set: result };
    });
}

function project(view, worlds, truth, seed, mode) {
    const changes = publicChanges(view);
    const observed = { ...view, log: changes.log };
    const facts = observeBeliefs(observed);
    const info = evidence(observed);
    info.changes = changes;
    for (const pokemon of facts.opponent.pokemon) if (changes.traced.has(pokemon.key)) pokemon.ability = 'trace';
    return worlds.map((world, index) => {
        const sets = disclose(world.sets, truth, mode);
        const position = construct(view, facts, info, sets, new PRNG(seedTuple(seed, index, 23)));
        return { position, weight: world.weight };
    });
}

function accuracy(view, worlds, truth) {
    const facts = observeBeliefs({ ...view, log: publicChanges(view).log });
    const metrics = { moves: [], ability: [], item: [], speed: [], stats: [], reserves: [] };
    const known = new Set(facts.opponent.pokemon.map(pokemon => pokemon.key));
    for (const [name, actual] of truth) {
        if (!known.has(name)) {
            metrics.reserves.push(worlds.reduce((total, world) => total + world.weight *
                Number(world.sets.some(entry => entry.set.species === actual.set.species)), 0));
            continue;
        }
        const observed = facts.opponent.pokemon.find(pokemon => pokemon.key === name);
        const predicted = worlds.map(world => world.sets.find(entry => entry.key === name).set);
        const probability = matches => predicted.reduce((total, set, index) =>
            total + worlds[index].weight * Number(matches(set)), 0);
        for (const move of actual.set.moves.map(move => Dex.toID(move))) {
            if (!observed.moves.includes(move)) metrics.moves.push(probability(set => set.moves.some(id => Dex.toID(id) === move)));
        }
        if (!observed.ability) metrics.ability.push(probability(set => Dex.toID(set.ability) === Dex.toID(actual.set.ability)));
        if (!observed.item?.last_revealed) metrics.item.push(probability(set => Dex.toID(set.item) === Dex.toID(actual.set.item)));
        if (!actual.active) continue;
        const results = worlds.map(world => {
            const battle = restorePosition(world.position, { mode: 'sample', seed: [1, 2, 3, 4] });
            try {
                const opponent = battle.getSide(view.side).foe.pokemon.find(pokemon => pokemon.fullname === name);
                return opponent?.storedStats;
            } finally { battle.destroy(); }
        });
        for (const stat of Object.keys(actual.stats)) {
            const match = worlds.reduce((total, world, index) => total + world.weight *
                Number(results[index]?.[stat] === actual.stats[stat]), 0);
            metrics.stats.push(match);
            if (stat === 'spe') metrics.speed.push(match);
        }
    }
    return metrics;
}

function committed(command) {
    const expected = canonical(command);
    return (board, request, message) => {
        const index = message.options.findIndex(option => canonical(option.command) === expected);
        if (index < 0 && canonical(message.command) !== expected) throw new InvalidBranch('committed response unavailable');
        return index;
    };
}

module.exports = { unpack, disclose, project, accuracy, committed };
