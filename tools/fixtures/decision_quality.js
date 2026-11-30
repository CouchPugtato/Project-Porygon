'use strict';

const {tacticalProbes, assertLegalTeams} = require('./tactical_reliability');
const {createHybridFixture} = require('./hybrid_cycle');

function teraProbe() {
    return {name: 'tera_resists_water', preferred: 'move 1 1 terastallize, move 1',
        alternative: 'move 1 1, move 1', response: 'move 1, move 1',
        create: () => createHybridFixture({changeTeams: teams => {
            Object.assign(teams[0][0], {species: 'Charizard', ability: 'Blaze', teraType: 'Grass',
                moves: ['flamethrower', 'protect']});
            teams[0][1].moves = ['protect'];
            Object.assign(teams[1][0], {species: 'Gastrodon', ability: 'Sticky Hold', moves: ['surf']});
            teams[1][1].moves = ['irondefense'];
        }})};
}

function decisionCases() {
    const skills = {ground_immunity: 'targeting', protected_target: 'protection',
        priority_flinch_prevents_faster_knockout: 'speed_and_priority', switch_into_fire_immunity: 'switching',
        protect_partner_from_spread_damage: 'partner_interaction', tera_resists_water: 'tera'};
    const probes = [...tacticalProbes().filter(probe => skills[probe.name]), teraProbe()];
    return ['development', 'evaluation'].flatMap(split => probes.map(probe => ({
        id: `${split}_${probe.name}`, split, skill: skills[probe.name],
        preferred: probe.preferred, reference: probe.alternative, response: probe.response,
        create() {
            const original = probe.create();
            try {
                const teams = original.sides.map(side => side.pokemon.map(mon => structuredClone(mon.set)));
                const battle = createHybridFixture({changeTeams: selected => {
                    selected[0] = teams[0]; selected[1] = teams[1];
                    // predeclared stat variation across splits without changing tactical expectations
                    if (split === 'evaluation') for (const team of selected) for (const mon of team)
                        mon.ivs = {hp: 25, atk: 31, def: 25, spa: 31, spd: 25, spe: 31};
                }});
                try { assertLegalTeams(battle); return battle; }
                catch (error) { battle.destroy(); throw error; }
            } finally { original.destroy(); }
        }})));
}

module.exports = {decisionCases};
