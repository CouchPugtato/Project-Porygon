'use strict';

const {pool} = require('./entity_teams');
const {TeamValidator} = require('../external/pokemon-showdown/dist/sim/team-validator');

function members(lines) {
    return lines.map(line => {
        const [species, ability, ...moves] = line.split(' ');
        return {species, ability, moves, level: 80, nature: 'Serious', evs: {hp: 1}};
    });
}

const additions = members([
    'Grumpig ThickFat Psychic ShadowBall Protect DazzlingGleam',
    'Gengar CursedBody ShadowBall SludgeBomb Thunderbolt Protect',
    'Dragonair ShedSkin DragonPulse IceBeam Thunderbolt Protect',
    'Pawmot IronFist ThunderPunch CloseCombat IcePunch Protect',
    'Quaquaval Torrent AquaStep CloseCombat IceSpinner Protect',
    'Skeledirge Blaze TorchSong ShadowBall EarthPower Protect',
    'Feraligatr Torrent Waterfall Crunch IcePunch Protect',
    'Torterra Overgrow WoodHammer Earthquake RockSlide Protect',
    'Decidueye Overgrow LeafBlade SpiritShackle BraveBird Protect',
    'Primarina Torrent Moonblast Surf IceBeam Protect',
    'Infernape Blaze FlareBlitz CloseCombat MachPunch Protect',
    'Chesnaught Overgrow SeedBomb DrainPunch RockSlide Protect',
    'Luxray Intimidate WildCharge Crunch IceFang Protect',
    'Farigiraf ArmorTail Psychic HyperVoice HelpingHand Protect',
    'Floatzel SwiftSwim Waterfall IcePunch AquaJet Protect',
    'Kingdra SwiftSwim DragonPulse Surf IceBeam Protect',
    'Toxtricity PunkRock Overdrive SludgeBomb Boomburst Protect',
    'Salazzle Corrosion Flamethrower SludgeBomb DragonPulse Protect',
    'Altaria NaturalCure DragonPulse Moonblast Tailwind Protect',
    'Ninetales FlashFire Flamethrower DarkPulse HelpingHand Protect',
    'Froslass CursedBody IceBeam ShadowBall IcyWind Protect',
    'Avalugg Sturdy Avalanche BodyPress Earthquake Protect',
    'Scyther Technician AerialAce XScissor QuickAttack Protect',
    'Kleavor Sharpness StoneAxe XScissor AerialAce Protect',
]);

const unseen = members([
    'Baxcalibur ThermalExchange DragonClaw IcicleCrash Earthquake Protect',
    'Florges FlowerVeil Moonblast Psychic HelpingHand Protect',
    'Magmortar FlameBody Flamethrower Psychic Thunderbolt Protect',
    'Golduck CloudNine Surf IceBeam Psychic Protect',
    'Copperajah SheerForce IronHead RockSlide PlayRough Protect',
    'Passimian Defiant CloseCombat RockSlide KnockOff Protect',
    'Sceptile Overgrow LeafBlade DragonClaw RockSlide Protect',
    'Tyranitar SandStream Crunch RockSlide Earthquake Protect',
    'Flygon Levitate DragonClaw Earthquake FirePunch Protect',
    'Reuniclus MagicGuard Psychic ShadowBall TrickRoom Protect',
    'Electivire MotorDrive ThunderPunch IcePunch FirePunch Protect',
    'Honchkrow SuperLuck BraveBird NightSlash Tailwind Protect',
]);

// two independent orders per stage for equal species exposure
function rosters(entries, count, seed) {
    const teams = [];
    for (let round = 0; round < count; round++) {
        const order = [...entries];
        for (let i = order.length - 1; i > 0; i--) {
            seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
            const j = Math.floor((seed / 4294967296) * (i + 1));
            [order[i], order[j]] = [order[j], order[i]];
        }
        for (let i = 0; i < order.length; i += 6) teams.push(order.slice(i, i + 6));
    }
    return teams;
}

function curriculum() {
    const original = pool();
    const training = original.slice(0, 4).flat().concat(additions);
    const known = new Set(original.flat().map(p => p.species));
    for (const entry of [...additions, ...unseen]) {
        if (known.has(entry.species)) throw new Error('repeated species ' + entry.species);
        known.add(entry.species);
    }
    const stages = [0, 10, 10, 20, 20, 30].map((tactical, i) =>
        ({tactical, teams: rosters(training, 2, 47101 + i)}));
    const teams = [...stages[0].teams, ...original.slice(16, 24), ...rosters(unseen, 4, 47199)];
    const validator = new TeamValidator('gen9doublesou');
    const unique = new Set();
    for (const team of [...stages.flatMap(s => s.teams), ...teams.slice(16)]) {
        const key = team.map(p => p.species).sort().join();
        if (unique.has(key)) throw new Error('duplicate team ' + key);
        unique.add(key);
        const errors = validator.validateTeam(structuredClone(team));
        if (errors) throw new Error(errors.join('\n'));
    }
    return {stages, teams};
}

module.exports = {curriculum};
