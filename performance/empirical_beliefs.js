'use strict';

const { Dex } = require('../external/pokemon-showdown/dist/sim');
const { observeBeliefs } = require('../tools/belief_state');
const { validateHypotheticalSet } = require('../tools/hypothesis_legality');
const { seedTuple } = require('../tools/counterfactual_rollout');
const { publicChanges } = require('./observed_board');
const { WeightedWorlds } = require('./weighted_worlds');
const { InvalidBranch } = require('./rollout_pair');
const { speedEvidence, speedLikelihood } = require('./speed_evidence');

function visibleOpponents(view) {
    const changes = publicChanges(view);
    const facts = observeBeliefs({ ...view, log: changes.log });
    for (const member of facts.opponent.pokemon) if (changes.traced.has(member.key)) member.ability = 'trace';
    return facts.opponent.pokemon;
}

function support(member, set) {
    const observed = member.moves.filter(move => set.moves.includes(move)).length;
    const item = member.item?.last_revealed;
    const matchingItem = item && Dex.toID(set.item) === item;
    const matchingAbility = member.ability && Dex.toID(set.ability) === member.ability;
    return 1 + observed * observed + 2 * Number(Boolean(matchingItem)) + Number(Boolean(matchingAbility));
}

class TeamHistory {
    constructor(baseline) {
        this.baseline = baseline;
        this.reserves = baseline.pool.slice();
        this.bySpecies = new Map();
        this.partners = new Map();
    }

    add(team, validated = false) {
        const entries = team.map(member => {
            const { species, level, gender, ability, item, moves, teraType, nature, ivs, evs } = member;
            const set = { species, name: species, level, gender, ability, item, moves, teraType, nature, ivs, evs };
            return { base: Dex.species.get(species).baseSpecies, set };
        }).filter(entry => validated || !validateHypotheticalSet(structuredClone(entry.set)));
        for (const entry of entries) {
            const species = Dex.toID(entry.set.species);
            if (!this.bySpecies.has(species)) {
                this.bySpecies.set(species, []);
                this.partners.set(species, []);
            }
            this.bySpecies.get(species).push(entry);
            this.partners.get(species).push(...entries.filter(other => other !== entry));
            this.reserves.push(entry);
        }
        return entries.map(entry => entry.set);
    }

    condition(view) {
        const members = visibleOpponents(view);
        const bySpecies = new Map();
        const reservePool = this.reserves.slice();
        for (const member of members) {
            const entries = this.bySpecies.get(member.species) ?? [];
            const historical = this.baseline.bySpecies.get(member.species) ?? [];
            const proposals = historical.slice();
            for (const entry of entries) {
                const copies = support(member, entry.set);
                for (let index = 0; index < copies; index++) proposals.push(entry);
            }
            if (proposals.length) bySpecies.set(member.species, proposals);
            const partners = this.partners.get(member.species);
            if (!partners?.length) continue;
            const mass = this.reserves.length * 0.25 * entries.length / (entries.length + 12) / members.length;
            for (let index = 0; index < mass; index++) reservePool.push(partners[index % partners.length]);
        }
        return { bySpecies, pool: reservePool, rebuild: true };
    }
}

function normalize(worlds, observations) {
    let total = 0;
    for (const world of worlds) {
        world.weight *= speedLikelihood(world.sets, observations);
        total += world.weight;
    }
    if (!(total > 0)) throw new InvalidBranch('no consistent worlds');
    for (const world of worlds) world.weight /= total;
    return 1 / worlds.reduce((sum, world) => sum + world.weight ** 2, 0);
}

function informedWorlds(history, view, seed, deadline = Infinity, dynamic = true) {
    const beliefs = new WeightedWorlds(history.condition(view), seedTuple(seed, 0, 219));
    const observations = dynamic ? speedEvidence(view) : [];
    const attempt = () => {
        beliefs.update(view, deadline);
        if (beliefs.worlds.length !== 8) throw new InvalidBranch('incomplete empirical worlds');
        return normalize(beliefs.worlds, observations);
    };
    let effective = attempt();
    if (effective < 4 && performance.now() < deadline) {
        beliefs.last = null;
        effective = attempt();
    }
    if (effective < 4) throw new InvalidBranch('weak empirical evidence');
    return { worlds: beliefs.worlds, effective, comparisons: observations.length };
}

module.exports = { visibleOpponents, TeamHistory, informedWorlds, normalize };
