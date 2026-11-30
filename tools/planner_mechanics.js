'use strict';

const {isDeepStrictEqual} = require('node:util');
const {Dex} = require('../external/pokemon-showdown/dist/sim/dex');
const {restorePosition, playerObservation, pendingSides} = require('./position_simulator');
const {observeBeliefs} = require('./belief_state');

function rollReplay(position, choices, seed, side, rolls) {
    const battle = restorePosition(position, {mode: 'sample', seed});
    let count = 0;
    try {
        const native = battle.randomizer;
        battle.randomizer = function (damage) {
            const roll = rolls[count++] ?? rolls.at(-1) ?? 0, random = this.random;
            // consume the native draw even when exploring a different legal damage roll
            // accuracy critical hits secondary effects and ordering keep their seeded draws
            this.random = function (...args) {
                const drawn = random.apply(this, args);
                return args.length === 1 && args[0] === 16 ? roll : drawn;
            };
            try { return native.call(this, damage); }
            finally { this.random = random; }
        };
        const required = pendingSides(battle);
        if (required.length !== Object.keys(choices).length || required.some(side => typeof choices[side] !== 'string'))
            throw new Error('roll diagnostic requires complete native choices');
        for (const id of required) if (!battle.choose(id, choices[id]))
            throw new Error(`roll diagnostic rejected ${id} choice`);
        return {observation: playerObservation(battle, side), count};
    } finally { battle.destroy(); }
}

async function diagnoseRolls(position, choices, seed, expected, budget, loss) {
    const report = {status: 'inconclusive', trials: 0, max_damage_events: 0, conditional: true,
        exhaustive: false, training_eligible: false, witness_eligible: false,
        scope: 'fixed build choices seed and all nondamage randomness', best_loss: null};
    let best = null;
    const seen = new Set();
    const evaluate = async rolls => {
        if (!budget.available() || report.trials >= 64) return;
        const key = rolls.join(',');
        if (seen.has(key)) return;
        seen.add(key); budget.consume(); ++report.trials;
        if (report.trials % 16 === 0) await budget.wait?.();
        const trial = rollReplay(position, choices, seed, expected.side, rolls);
        report.max_damage_events = Math.max(report.max_damage_events, trial.count);
        const distance = loss(trial.observation, expected);
        if (!best || distance < best.loss) best = {rolls, loss: distance, count: trial.count};
        if (isDeepStrictEqual(trial.observation, expected)) report.status = 'conditional_legal_roll_match';
    };
    // uniform roll sweeps are exhaustive only when no branch uses more than one roll
    // further coordinate trials guide proposals but cannot rule out a joint roll assignment
    for (let roll = 0; roll < 16 && budget.available(); ++roll) await evaluate([roll]);
    if (report.trials === 16 && report.max_damage_events <= 1) {
        report.exhaustive = true;
        if (report.status === 'inconclusive') report.status = 'no_roll_match_under_fixed_events';
    }
    for (let index = 0; index < Math.min(8, best?.count || 0) && report.status === 'inconclusive'; ++index) {
        const base = Array.from({length: best.count}, (_, i) => best.rolls[i] ?? best.rolls.at(-1));
        for (const value of [0, 4, 8, 12, 15]) {
            const proposal = [...base]; proposal[index] = value;
            await evaluate(proposal);
        }
    }
    report.best_loss = best?.loss ?? null;
    // forced rolls are diagnostic evidence only and never a natural seeded witness
    return report;
}

function redirectAlternatives(sets, facts, before, actual, expected) {
    let mismatch = -1;
    for (let index = before.log.length; index < expected.log.length; ++index)
        if (actual.log[index] !== expected.log[index]) { mismatch = index; break; }
    if (mismatch < 0) return [];
    const a = actual.log[mismatch]?.split('|'), b = expected.log[mismatch].split('|');
    if (a?.[1] !== 'move' || b[1] !== 'move' || a[2] !== b[2] || a[3] !== b[3] || a[4] === b[4] ||
            !/^p[12][ab]: /.test(a[4] || '') || !/^p[12][ab]: /.test(b[4] || '')) return [];
    const active = new Set(Object.values(observeBeliefs(before).opponent.active)), proposals = [];
    for (const entry of sets.filter(entry => active.has(entry.key))) {
        const known = facts.opponent.pokemon.find(mon => mon.key === entry.key);
        if (!known || known.ability) continue;
        const abilities = Object.values(Dex.species.get(entry.set.species).abilities).map(name => Dex.abilities.get(name));
        // native redirection hooks motivate alternatives without assuming an actual hidden ability
        // changing the opening still requires every recorded boundary to replay exactly
        if (!abilities.some(ability => ability.onAnyRedirectTarget)) continue;
        for (const ability of abilities) {
            if (ability.id === Dex.abilities.get(entry.set.ability).id) continue;
            const proposal = structuredClone(sets);
            proposal.find(mon => mon.key === entry.key).set.ability = ability.name;
            proposals.push(proposal);
            if (proposals.length >= 8) return proposals;
        }
    }
    return proposals;
}

function itemConflictAlternatives(sets, facts, before, actual, expected) {
    let index = before.log.length;
    while (index < expected.log.length && actual.log[index] === expected.log[index]) ++index;
    const parts = actual.log[index]?.split('|');
    if (!parts) return [];
    const source = parts.find(part => part.startsWith('[from] item: '));
    if (!source || !/^p[12][ab]: /.test(parts[2] || '')) return [];
    const key = parts[2].replace(/^(p[12])[ab]: /, '$1: ');
    const known = facts.opponent.pokemon.find(mon => mon.key === key);
    const entry = sets.find(mon => mon.key === key);
    if (!known || known.item || !entry || !Dex.items.get(entry.set.item).id ||
            Dex.items.get(entry.set.item).id !== Dex.items.get(source.slice('[from] item: '.length)).id) return [];
    // removal of an unobserved item as a proposal rather than a recovered fact
    // unchanged stats and moves with the full history still required to match
    const proposal = structuredClone(sets);
    proposal.find(mon => mon.key === key).set.item = '';
    return [proposal];
}

function damageInvestmentHints(sets, variables, before, actual, expected) {
    let move = null, attacker = null, index = before.log.length;
    for (; index < expected.log.length; ++index) {
        if (actual.log[index] !== expected.log[index]) break;
        const parts = expected.log[index].split('|');
        if (parts[1] === 'move') { move = Dex.moves.get(parts[3]); attacker = parts[2]; }
    }
    const hit = expected.log[index]?.split('|'), simulated = actual.log[index]?.split('|');
    if (hit?.[1] !== '-damage' || simulated?.[1] !== '-damage' || hit.length !== 4 || simulated.length !== 4 ||
            hit[2] !== simulated[2] || !move || !['Physical', 'Special'].includes(move.category) ||
            move.damage || move.damageCallback || move.overrideOffensiveStat || move.overrideDefensiveStat ||
            move.overrideOffensivePokemon || move.overrideDefensivePokemon) return [];
    const key = ident => ident?.replace(/^(p[12])[ab]: /, '$1: ');
    const health = condition => {
        const match = /^(\d+)\/(\d+)/.exec(condition || '');
        const fraction = match && Number(match[2]) > 0 ? Number(match[1]) / Number(match[2]) : null;
        return Number.isFinite(fraction) && fraction >= 0 && fraction <= 1 ? fraction : null;
    };
    let previous = health(before.request?.side?.pokemon?.find(mon => mon.ident === key(hit[2]))?.condition);
    // latest public health before this hit including earlier hits in the same turn
    for (const line of expected.log.slice(previous === null ? 0 : before.log.length, index)) {
        const parts = line.split('|');
        if (key(parts[2]) !== key(hit[2])) continue;
        if (['-damage', '-heal', '-sethp'].includes(parts[1])) previous = health(parts[3]);
        if (['switch', 'drag'].includes(parts[1])) previous = health(parts[4]);
    }
    const observed = health(hit[3]), predicted = health(simulated[3]);
    if (previous === null || observed === null || predicted === null ||
            observed <= 0 || predicted <= 0 || observed === predicted || previous <= observed || previous <= predicted) return [];
    const ratio = (previous - observed) / (previous - predicted);
    const offense = move.category === 'Physical' ? 'atk' : 'spa';
    const defense = move.category === 'Physical' ? 'def' : 'spd';
    const hints = [];
    for (const variable of variables) {
        const attacking = variable.key === key(attacker) && variable.stat === offense;
        const defending = variable.key === key(hit[2]) && ['hp', defense].includes(variable.stat);
        if (!attacking && !defending) continue;
        const set = sets.find(entry => entry.key === variable.key)?.set;
        if (!set) continue;
        const species = Dex.species.get(set.species), nature = Dex.natures.get(set.nature);
        const level = set.level || 100, stat = variable.stat;
        const center = (set.ivs?.[stat] ?? 31) + Math.floor((set.evs?.[stat] || 0) / 4);
        const multiplier = nature.plus === stat ? 1.1 : nature.minus === stat ? 0.9 : 1;
        const raw = effort => {
            const base = Math.floor((2 * species.baseStats[stat] + effort) * level / 100);
            if (stat === 'hp') return species.baseStats.hp === 1 ? 1 : base + level + 10;
            return Math.floor((base + 5) * multiplier);
        };
        const desired = raw(center) * (attacking ? ratio : 1 / ratio);
        // approximate ratios for proposals only with rounding modifiers and coupled stats left to native replay
        const values = Array.from({length: 95}, (_, effective) => effective)
            .filter(value => (raw(value) - raw(center)) * (desired - raw(center)) > 0)
            .sort((a, b) => Math.abs(raw(a) - desired) - Math.abs(raw(b) - desired) || Math.abs(a - center) - Math.abs(b - center))
            .slice(0, 3);
        if (values.length) hints.push({...variable, values});
    }
    return hints;
}

function mechanicalAlternatives(sets, facts, variables, speedFirst) {
    const proposals = [];
    const add = (entry, field, value) => {
        if (entry.set[field] === value) return;
        const changed = structuredClone(sets);
        changed.find(mon => mon.key === entry.key).set[field] = value;
        proposals.push(changed);
    };
    for (const entry of sets.filter(entry => variables.some(variable => variable.key === entry.key))) {
        const known = facts.opponent.pokemon.find(mon => mon.key === entry.key);
        if (!known) continue;
        if (!known.ability) for (const ability of Object.values(Dex.species.get(entry.set.species).abilities))
            add(entry, 'ability', ability);
        // alternatives selected by mechanics rather than published teams or frequency priors
        if (!known.item) for (const item of speedFirst ? ['Choice Scarf', 'Iron Ball', 'Lagging Tail', ''] :
            ['Life Orb', 'Choice Band', 'Choice Specs', 'Assault Vest', 'Eviolite', 'Leftovers', 'Sitrus Berry', ''])
            add(entry, 'item', item);
        const stats = variables.filter(variable => variable.key === entry.key).map(variable => variable.stat);
        for (const nature of Dex.natures.all()) if (stats.includes(nature.plus) || stats.includes(nature.minus))
            add(entry, 'nature', nature.name);
    }
    return proposals.slice(0, 96);
}

function investmentRanges(candidates, variables) {
    return variables.map(({key, stat}) => {
        const values = candidates.map(sets => sets.find(entry => entry.key === key)?.set)
            .filter(Boolean).map(set => (set.ivs?.[stat] ?? 31) + Math.floor((set.evs?.[stat] ?? 0) / 4));
        return {key, stat, sampled_values: [...new Set(values)].sort((a, b) => a - b),
            minimum: values.length ? Math.min(...values) : null, maximum: values.length ? Math.max(...values) : null};
    });
}

module.exports = {rollReplay, diagnoseRolls, redirectAlternatives, itemConflictAlternatives, damageInvestmentHints, mechanicalAlternatives, investmentRanges};
