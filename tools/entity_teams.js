'use strict';

const {TeamValidator} = require('../external/pokemon-showdown/dist/sim/team-validator');

// each roster uses only the species in its own split
const sets = [
    'Charizard Blaze Flamethrower AirSlash Protect DragonPulse',
    'Raichu Static Thunderbolt GrassKnot Protect QuickAttack',
    'Blastoise Torrent Surf IceBeam Protect WaterPulse',
    'Venusaur Overgrow EnergyBall SludgeBomb Protect EarthPower',
    'Arcanine Intimidate Flamethrower ExtremeSpeed Protect Crunch',
    'Vaporeon WaterAbsorb WaterPulse IceBeam Protect ShadowBall',
    'Garchomp RoughSkin DragonClaw Earthquake Protect RockSlide',
    'Sylveon Pixilate HyperVoice ShadowBall HelpingHand Protect',
    'Scizor Technician BulletPunch XScissor Protect IronHead',
    'Talonflame FlameBody BraveBird Tailwind FlareBlitz Protect',
    'Azumarill HugePower AquaJet PlayRough Protect Waterfall',
    'Umbreon Synchronize Snarl FoulPlay Protect HelpingHand',
    'Krookodile Intimidate Crunch RockSlide Earthquake Protect',
    'Lucario InnerFocus AuraSphere FlashCannon DarkPulse Protect',
    'Slowbro OwnTempo Psychic Surf TrickRoom Protect',
    'Torkoal WhiteSmoke HeatWave Protect EarthPower Flamethrower',
    'Meowscarada Overgrow FlowerTrick NightSlash Protect PlayRough',
    'Dragonite InnerFocus DragonClaw FirePunch Protect AquaTail',
    'Pikachu Static Thunderbolt QuickAttack Protect GrassKnot',
    'Heracross Guts CloseCombat Megahorn RockSlide Protect',
    'Glaceon IceBody IceBeam ShadowBall Protect HelpingHand',
    'Corviknight Pressure BraveBird IronHead Tailwind Protect',
    'Goodra SapSipper DragonPulse Flamethrower SludgeBomb Protect',
    'Gallade Sharpness PsychoCut SacredSword NightSlash Protect',
    'Gardevoir Telepathy Psychic ShadowBall Protect DazzlingGleam',
    'Jolteon VoltAbsorb Thunderbolt ShadowBall Protect QuickAttack',
    'Espeon Synchronize Psychic ShadowBall Protect DazzlingGleam',
    'Lapras ShellArmor IceBeam WaterPulse Protect Thunderbolt',
    'Flareon FlashFire FireFang QuickAttack Protect Bite',
    'Haxorus MoldBreaker DragonClaw Earthquake RockSlide Protect',
    'Staraptor Intimidate BraveBird CloseCombat Protect QuickAttack',
    'Leafeon LeafGuard LeafBlade XScissor Protect HelpingHand',
    'Gyarados Intimidate Waterfall Crunch IceFang Protect',
    'Metagross ClearBody IronHead ZenHeadbutt BulletPunch Protect',
    'Noivern Infiltrator DragonPulse AirSlash Tailwind Protect',
    'Hariyama ThickFat CloseCombat RockSlide Protect KnockOff',
    'Salamence Intimidate DragonClaw Flamethrower Protect AirSlash',
    'Milotic Competitive Surf IceBeam Protect HelpingHand',
    'Weavile Pressure IcePunch NightSlash Protect IceShard',
    'Delphox Blaze Psychic Flamethrower ShadowBall Protect',
    'Breloom Technician BulletSeed MachPunch Protect RockTomb',
    'Empoleon Torrent Surf FlashCannon IceBeam Protect',
    'Hydreigon Levitate DarkPulse DragonPulse Protect Flamethrower',
    'Clefairy FriendGuard HelpingHand Moonblast Protect IcyWind',
    'Hawlucha Limber Acrobatics CloseCombat Protect RockSlide',
    'Ampharos Static Thunderbolt PowerGem Protect DragonPulse',
    'Bronzong Levitate TrickRoom FlashCannon Psychic Protect',
    'Mudsdale Stamina HighHorsepower HeavySlam RockSlide Protect',
].map(line => {
    const [species, ability, ...moves] = line.split(' ');
    return {species, ability, moves, level: 80, nature: 'Serious', evs: {hp: 1}};
});

const training = [
    [0,1,2,6,7,8], [3,4,5,9,10,11], [12,13,14,15,16,17], [18,19,20,21,22,23],
    [7,12,0,19,21,5], [14,15,8,11,16,18], [9,17,1,3,20,23], [6,10,2,4,13,22],
    [21,6,11,17,18,3], [16,13,7,2,9,19], [4,20,12,23,0,14], [22,8,5,1,10,15],
    [10,11,0,13,20,17], [23,2,3,15,21,12], [19,9,4,8,18,14], [5,22,1,16,7,6],
];
const development = [
    [24,25,26,27,28,29], [30,31,32,33,34,35], [34,29,24,28,32,35], [27,33,25,26,30,31],
    [31,28,24,30,33,35], [32,26,25,27,29,34], [25,30,24,29,31,32], [35,27,26,28,33,34],
];
const confirmation = [
    [36,37,38,39,40,41], [42,43,44,45,46,47], [46,47,37,39,40,42], [43,38,36,41,44,45],
    [40,45,36,39,43,47], [44,41,37,38,42,46], [42,39,36,37,44,45], [38,43,40,41,46,47],
];

function pool() {
    const validator = new TeamValidator('gen9doublesou');
    const teams = [...training, ...development, ...confirmation].map(ids => ids.map(i => sets[i]));
    for (const team of teams) {
        const errors = validator.validateTeam(structuredClone(team));
        if (errors) throw new Error(errors.join('\n'));
    }
    return teams;
}

// each round gives every team both roles with a different opponent
function matchup(split, index) {
    const [offset, size] = {training: [0,16], development: [16,8], confirmation: [24,8]}[split];
    const block = Math.floor(index / 2);
    const first = block % size;
    const second = (first + 1 + Math.floor(block / size) % (size - 1)) % size;
    return [offset + first, offset + second];
}

module.exports = {pool, matchup};
