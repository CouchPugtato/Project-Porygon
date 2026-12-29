'use strict';

const { Dex } = require('../external/pokemon-showdown/dist/sim');

const identity = name => name.replace(/^(p[12])[ab]: /, '$1: ');

function speedMultiplier(item, ability, weather, terrain, paralyzed) {
    const held = Dex.toID(item);
    const skill = Dex.toID(ability);
    const boost = { chlorophyll: 'sunnyday', swiftswim: 'raindance', sandrush: 'sandstorm', slushrush: 'snowscape' };
    const fast = (weather && boost[skill] === weather) || (terrain && skill === 'surgesurfer');
    const status = paralyzed && skill === 'quickfeet' ? 3 : 1;
    return (held === 'choicescarf' ? 1.5 : held === 'ironball' ? 0.5 : 1) * (fast ? 2 : 1) * status;
}

function statsFor(set) {
    const species = Dex.species.get(set.species);
    const nature = Dex.natures.get(set.nature);
    const stats = {};
    for (const stat of ['atk', 'def', 'spa', 'spd', 'spe']) {
        const base = 2 * species.baseStats[stat] + (set.ivs?.[stat] ?? 31) + Math.floor((set.evs?.[stat] ?? 0) / 4);
        const neutral = Math.floor(base * set.level / 100) + 5;
        const multiplier = nature.plus === stat ? 110 : nature.minus === stat ? 90 : 100;
        stats[stat] = Math.floor(neutral * multiplier / 100);
    }
    return stats;
}

function speedEvidence(view) {
    const order = [];
    const actors = new Map();
    const tailwind = new Set();
    let reversed = false, previous, disrupted = false;
    let weather = '', terrain = false;
    const own = new Map(view.request.side.pokemon.map(member => [member.ident, member]));
    for (const line of view.log) {
        const [, event, name = '', detail = '', amount] = line.split('|');
        const key = identity(name);
        const side = name.slice(0, 2);
        const actor = actors.get(key);
        if (event === 'turn') {
            previous = null;
            disrupted = false;
        } else if (event === 'switch' || event === 'drag') {
            actors.set(key, { stage: 0, paralyzed: /\bpar\b/.test(amount) });
            previous = null;
        } else if (event === '-weather') {
            weather = Dex.toID(name);
            previous = null;
        } else if (event === '-fieldstart' || event === '-fieldend') {
            if (name.endsWith('Terrain')) terrain = event === '-fieldstart' && name === 'move: Electric Terrain';
            if (name === 'move: Trick Room') reversed = event === '-fieldstart';
            previous = null;
        } else if (event === '-sidestart' || event === '-sideend') {
            if (detail === 'move: Tailwind') {
                if (event === '-sidestart') tailwind.add(side);
                else tailwind.delete(side);
                previous = null;
            }
        } else if (actor && ['-boost', '-unboost', '-setboost'].includes(event) && detail === 'spe') {
            const delta = Number(amount) * (event === '-unboost' ? -1 : 1);
            actor.stage = Math.max(-6, Math.min(6, event === '-setboost' ? delta : actor.stage + delta));
            previous = null;
        } else if (event === '-clearallboost' || event === '-clearboost') {
            for (const [id, member] of actors) if (event === '-clearallboost' || id === key) member.stage = 0;
            previous = null;
        } else if (actor && (event === '-status' || event === '-curestatus')) {
            actor.paralyzed = event === '-status' && detail === 'par';
            previous = null;
        } else if (/Quick Claw|Custap Berry|Quick Draw|After You|Quash|Dancer|Instruct|Speed Swap/.test(line)) {
            disrupted = true;
        } else if (event === 'move') {
            const move = Dex.moves.get(detail);
            if (disrupted || !actor || !move.exists || move.category === 'Status' || line.includes('[from]') ||
                move.type === 'Flying' || move.id === 'grassyglide' || move.flags.heal) {
                previous = null;
                continue;
            }
            const stage = actor.stage;
            const multiplier = (stage >= 0 ? (2 + stage) / 2 : 2 / (2 - stage)) *
                (actor.paralyzed ? 0.5 : 1) * (tailwind.has(side) ? 2 : 1);
            const member = own.get(key);
            const known = member?.stats?.spe * speedMultiplier(member?.item, member?.ability, weather, terrain, actor.paralyzed);
            const current = { key, side, priority: move.priority, multiplier, known, paralyzed: actor.paralyzed };
            if (previous && previous.side !== side && previous.priority === current.priority) {
                const [ally, foe] = side === view.side ? [current, previous] : [previous, current];
                if (ally.known) order.push({ key: foe.key, faster: (previous === foe) !== reversed,
                    threshold: ally.known * ally.multiplier / foe.multiplier, weather, terrain, paralyzed: foe.paralyzed });
            }
            previous = current;
        }
    }
    return order;
}

function speedLikelihood(sets, observations) {
    if (!observations.length) return 1;
    const opponents = new Map(sets.map(({ key, set }) => [key, set]));
    let loss = 0;
    for (const { key, faster, threshold, weather, terrain, paralyzed } of observations) {
        const set = opponents.get(key);
        if (!set) continue;
        const speed = statsFor(set).spe * speedMultiplier(set.item, set.ability, weather, terrain, paralyzed);
        if (Math.abs(speed - threshold) <= 1) continue;
        if ((speed > threshold) !== faster) loss++;
    }
    return Math.exp(-Math.min(2, loss / Math.sqrt(observations.length)));
}

module.exports = { statsFor, speedEvidence, speedLikelihood };
