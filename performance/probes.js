'use strict';

const {Dex} = require('../external/pokemon-showdown/dist/sim');

// neutral stats for the controlled level eighty format
const stat = base => Math.floor((2 * base + 31) * 0.8) + 5;

function estimate(move, actor, target) {
    const type = move.type;
    const multiplier = Dex.getImmunity(type,target.types) ? 2 ** Dex.getEffectiveness(type,target.types) : 0;
    const physical = move.category === 'Physical';
    const atk = actor.stats[physical ? 'atk' : 'spa'];
    const def = stat(target.baseStats[physical ? 'def' : 'spd']);
    const stab = Dex.species.get(actor.details.split(',')[0]).types.includes(type) ? 1.5 : 1;
    const hit = move.accuracy === true ? 1 : move.accuracy / 100;
    return {multiplier,damage: (34 * move.basePower * atk / def / 50 + 2) * stab * multiplier * hit * 0.925,
        faster: actor.stats.spe > stat(target.baseStats.spe)};
}

// first turn only to avoid using stale information after switches and transformations
function opening(trace) {
    const active = {};
    let request;
    for (const row of trace) {
        if (row.line?.startsWith('|switch|')) {
            const [, , slot, details] = row.line.split('|');
            active[slot.slice(0,3)] = Dex.species.get(details.split(',')[0]);
        }
        if (row.type === 'request') request = row.payload;
        if (row.type !== 'decision_accepted') continue;
        const side = request.side.id === 'p1' ? 'p2' : 'p1';
        const foes = [active[side+'a'],active[side+'b']];
        const result = {choices:[],attacks:0,immune:0,preferred:0,alternatives:0,faster:0,
            effective:0,slow:0,priority:0,damage:0,best:0,damagingOptions:0};
        for (const [slot, part] of row.command.replace('/choose ','').split(', ').entries()) {
            const match = /^move (\d+)(?: terastallize)?(?: (-?[12]))?$/.exec(part);
            if (!match) { result.choices.push(part); continue; }
            const moves = request.active[slot].moves;
            const actor = request.side.pokemon[slot];
            const move = Dex.moves.get(moves[Number(match[1])-1].id);
            result.choices.push(part.replace(/^move \d+/,move.id));
            const index = Number(match[2])-1;
            if (!foes[index] || !move.basePower || move.category === 'Status') continue;
            const values = foes.map(target => estimate(move,actor,target));
            const chosen = values[index];
            result.attacks++;
            result.immune += Number(chosen.multiplier === 0);
            result.effective += Number(chosen.multiplier > 1);
            result.damage += chosen.damage;
            result.faster += Number(chosen.faster);
            if (!chosen.faster) {
                result.slow++;
                result.priority += Number(move.priority > 0);
            }
            if (Math.abs(values[0].damage-values[1].damage) > 1) {
                result.alternatives++;
                result.preferred += Number(chosen.damage > values[1-index].damage);
            }
            const options = moves.filter(m => !m.disabled && ['normal','any','adjacentFoe'].includes(m.target))
                .map(m => Dex.moves.get(m.id)).filter(m => m.basePower && m.category !== 'Status');
            if (options.length > 1) {
                result.damagingOptions++;
                result.best += Number(options.every(m => estimate(m,actor,foes[index]).damage <= chosen.damage + 1));
            }
        }
        return result;
    }
    throw Error('missing opening');
}

module.exports = {opening,estimate};
