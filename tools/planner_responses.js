'use strict';

const {Dex} = require('../external/pokemon-showdown/dist/sim/dex');
const {FORMAT} = require('./position_simulator');
const {observeBeliefs} = require('./belief_state');
const {decisionActions} = require('./planner_actions');

function rankResponses(view, count, rng) {
    if (!Number.isInteger(count) || count < 1 || count > 8)
        throw new Error('response count must be within 1..8');
    const turns = decisionActions(view).turns;
    if (view.phase !== 'move' || !turns.length)
        return {commands: turns.slice(0, count).map(turn => turn.command), coverage: null};
    const dex = Dex.forFormat(FORMAT), beliefs = observeBeliefs(view);
    const own = view.request.side.pokemon.filter(mon => mon.active);
    const foes = ['a', 'b'].map(slot => beliefs.opponent.pokemon.find(mon => mon.key === beliefs.opponent.active[slot]));
    const describe = turn => {
        const damage = [0, 0], features = new Set();
        let penalty = 0;
        for (const [slot, action] of turn.actions.entries()) {
            if (action.kind !== 'move') { if (action.kind === 'switch') penalty += 0.05; continue; }
            const move = dex.moves.get(view.request.active[slot].moves[action.move - 1].id);
            if (action.tera) penalty += 0.01;
            if (move.category === 'Status') continue;
            const mon = own[slot], species = dex.species.get(mon.details.split(',')[0]);
            const level = Number(/(?:^|, )L(\d+)/.exec(mon.details)?.[1] || 100);
            const type = action.tera ? mon.teraType : mon.terastallized;
            const originalStab = species.types.includes(move.type);
            const stab = originalStab && type === move.type ? 2 : originalStab || type === move.type ? 1.5 : 1;
            const spread = ['allAdjacent', 'allAdjacentFoes'].includes(move.target);
            const targets = spread ? [0, 1] : action.target > 0 ? [action.target - 1] : [];
            if (action.target < 0) penalty += 1;
            // public species bulk as a proposal estimate rather than a damage oracle
            // native rollouts still resolve abilities stats items and field effects
            for (const target of targets) {
                const foe = foes[target];
                if (!foe || foe.fainted) continue;
                const opposing = dex.species.get(foe.species);
                const types = foe.tera_type ? [dex.types.get(foe.tera_type).name] : opposing.types;
                if (!dex.getImmunity(move.type, types)) continue;
                const effectiveness = 2 ** dex.getEffectiveness(move.type, types);
                const physical = move.category === 'Physical';
                const attack = mon.stats[physical ? 'atk' : 'spa'];
                const defense = (2 * opposing.baseStats[physical ? 'def' : 'spd'] + 31) * foe.level / 100 + 5;
                const hp = (2 * opposing.baseStats.hp + 31) * foe.level / 100 + foe.level + 10;
                const power = move.basePower || 0;
                let amount = ((2 * level / 5 + 2) * power * attack / defense / 50 + 2) * stab * effectiveness;
                if (typeof move.damage === 'number') amount = move.damage;
                else if (move.damage === 'level') amount = level;
                else if (!power) amount = 0;
                amount *= move.accuracy === true ? 1 : move.accuracy / 100;
                if (spread) amount *= 0.75;
                const fraction = amount / hp;
                damage[target] += fraction;
                if (fraction > 0) {
                    features.add(`target_${target + 1}`);
                    if (move.priority > 0) features.add('priority');
                    if (spread) features.add('spread');
                }
            }
            if (move.target === 'allAdjacent') penalty += 0.15;
        }
        for (const [target, fraction] of damage.entries()) {
            if (fraction > 0 && fraction >= (foes[target]?.health?.upper ?? 1))
                features.add(`potential_ko_${target + 1}`);
        }
        return {command: turn.command, features,
            pressure: damage.reduce((sum, fraction, target) => sum + Math.min(fraction,
                foes[target]?.health?.upper ?? 1), 0) - penalty};
    };
    const pool = turns.map(describe);
    // seeded ties without looking at the opposing selected command
    for (let i = pool.length - 1; i > 0; --i) {
        const j = rng.random(i + 1); [pool[i], pool[j]] = [pool[j], pool[i]];
    }
    const selected = [], covered = new Set();
    const weight = feature => feature.startsWith('target_') ? 0.8 : feature.startsWith('potential_ko_') ? 0.6 : 0.35;
    while (selected.length < Math.min(count, pool.length)) {
        const score = entry => entry.pressure + [...entry.features].reduce((sum, feature) =>
            sum + (covered.has(feature) ? 0 : weight(feature)), 0);
        const remaining = pool.filter(entry => !selected.includes(entry));
        remaining.sort((a, b) => score(b) - score(a));
        const entry = remaining[0]; selected.push(entry);
        entry.features.forEach(feature => covered.add(feature));
    }
    const available = new Set(pool.flatMap(entry => [...entry.features]));
    return {commands: selected.map(entry => entry.command).sort(), coverage: {
        available: [...available].sort(), covered: [...covered].sort(),
        missing: [...available].filter(feature => !covered.has(feature)).sort(),
        scoring: 'public_species_bulk_attack_proxy_not_knockout_probability'}};
}

module.exports = {rankResponses};
