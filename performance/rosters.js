'use strict';

const {TeamValidator} = require('../external/pokemon-showdown/dist/sim/team-validator');
const {Dex} = require('../external/pokemon-showdown/dist/sim');

function members(text) {
    return text.trim().split('\n').map(line => {
        const [species, ability, ...moves] = line.trim().split(' ');
        return {species, ability, moves, level: 80, nature: 'Serious', evs: {hp: 1}};
    });
}

// manually specified moves and abilities independent of published sets
const additions = members(
    'Abomasnow SnowWarning Blizzard EnergyBall IceShard Protect\n' +
    'Arboliva SeedSower EnergyBall HyperVoice EarthPower Protect\n' +
    'Armarouge FlashFire ArmorCannon Psychic TrickRoom Protect\n' +
    'Bellibolt Electromorphosis ParabolicCharge MuddyWater AcidSpray Protect\n' +
    'Blaziken SpeedBoost BlazeKick CloseCombat RockSlide Protect\n' +
    'Chandelure FlashFire HeatWave ShadowBall EnergyBall Protect\n' +
    'Clawitzer MegaLauncher WaterPulse DarkPulse AuraSphere Protect\n' +
    'Clodsire WaterAbsorb PoisonJab Earthquake Recover Protect\n' +
    'Crawdaunt Adaptability Crabhammer KnockOff AquaJet Protect\n' +
    'Dachsbun WellBakedBody PlayRough BodyPress HelpingHand Protect\n' +
    'Dondozo Unaware Liquidation BodyPress HeavySlam Protect\n' +
    'Dragalge Adaptability DracoMeteor SludgeBomb HydroPump Protect\n' +
    'Dragapult ClearBody DragonDarts DragonClaw SuckerPunch Protect\n' +
    'Duraludon Stalwart FlashCannon DragonPulse Thunderbolt Protect\n' +
    'Eelektross Levitate Discharge Flamethrower GigaDrain Protect\n' +
    'Alcremie SweetVeil DazzlingGleam HelpingHand Recover Protect\n' +
    'Exeggutor Chlorophyll Psychic LeafStorm TrickRoom Protect\n' +
    'Falinks Defiant CloseCombat IronHead RockSlide Protect\n' +
    'Flamigo Scrappy BraveBird CloseCombat Tailwind Protect\n' +
    'Garganacl PurifyingSalt SaltCure BodyPress Recover Protect\n' +
    'Gholdengo GoodAsGold MakeItRain ShadowBall Thunderbolt Protect\n' +
    'Glimmora ToxicDebris PowerGem SludgeWave EarthPower Protect\n' +
    'Gliscor HyperCutter Earthquake RockSlide Acrobatics Protect\n' +
    'Granbull Intimidate PlayRough Crunch FirePunch Protect\n' +
    'Hatterene MagicBounce Psychic DazzlingGleam TrickRoom Protect\n' +
    'Houndoom FlashFire DarkPulse HeatWave Snarl Protect\n' +
    'Incineroar Intimidate FakeOut FlareBlitz KnockOff Protect\n' +
    'Indeedee PsychicSurge Psychic DazzlingGleam HelpingHand Protect\n' +
    'Kilowattrel Competitive Thunderbolt AirSlash Tailwind Protect\n' +
    'Kingambit Defiant KowtowCleave IronHead SuckerPunch Protect\n' +
    'Kommo-o Bulletproof ClangingScales AuraSphere Flamethrower Protect\n' +
    'Klawf ShellArmor RockSlide HighHorsepower XScissor Protect\n' +
    'Lanturn VoltAbsorb Surf Thunderbolt IceBeam Protect\n' +
    'Lilligant Chlorophyll LeafStorm PollenPuff HelpingHand Protect\n' +
    'Ludicolo SwiftSwim FakeOut GigaDrain HydroPump Protect\n' +
    'Magnezone Sturdy Discharge FlashCannon ThunderWave Protect\n' +
    'Mamoswine ThickFat Earthquake IcicleCrash IceShard Protect\n' +
    'Masquerain Intimidate BugBuzz AirSlash Tailwind Protect\n' +
    'Mienshao InnerFocus FakeOut CloseCombat KnockOff Protect\n' +
    'Mimikyu Disguise PlayRough ShadowClaw TrickRoom Protect\n' +
    'Pelipper Drizzle Hurricane WeatherBall Tailwind Protect\n' +
    'Politoed Drizzle MuddyWater IceBeam HelpingHand Protect\n' +
    'Rhyperior SolidRock RockSlide HighHorsepower IcePunch Protect\n' +
    'Rillaboom GrassySurge FakeOut WoodHammer GrassyGlide Protect\n' +
    'Rotom-Wash Levitate HydroPump Thunderbolt WillOWisp Protect\n' +
    'Sableye Prankster FakeOut WillOWisp FoulPlay Protect\n' +
    'Tinkaton MoldBreaker GigatonHammer PlayRough FakeOut Protect\n' +
    'Whimsicott Prankster Tailwind Moonblast HelpingHand Protect');

const reserved = members(
    'Eiscue IceFace IceSpinner Liquidation IronHead Protect\n' +
    'Arbok Intimidate GunkShot Crunch Earthquake Protect\n' +
    'Beartic SlushRush IcicleCrash Superpower AquaJet Protect\n' +
    'Blissey NaturalCure HyperVoice IceBeam HelpingHand Protect\n' +
    'Braviary Defiant BraveBird CloseCombat Tailwind Protect\n' +
    'Camerupt SolidRock HeatWave EarthPower FlashCannon Protect\n' +
    'Cetitan ThickFat IceSpinner HeavySlam Earthquake Protect\n' +
    'Cinderace Blaze PyroBall SuckerPunch HighJumpKick Protect\n' +
    'Coalossal SteamEngine HeatWave PowerGem EarthPower Protect\n' +
    'Cramorant GulpMissile Surf Hurricane Tailwind Protect\n' +
    'Cyclizar ShedSkin DragonClaw KnockOff BreakingSwipe Protect\n' +
    'Dewgong ThickFat Surf IceBeam IcyWind Protect\n' +
    'Donphan Sturdy Earthquake IceShard RockSlide Protect\n' +
    'Drifblim Unburden ShadowBall AirSlash Tailwind Protect\n' +
    'Dudunsparce SereneGrace HyperDrill RockSlide Earthquake Protect\n' +
    'Electrode Static Thunderbolt Discharge LightScreen Protect\n' +
    'Gogoat SapSipper HornLeech HighHorsepower RockSlide Protect\n' +
    'Gothitelle Competitive Psychic Thunderbolt TrickRoom Protect\n' +
    'Greninja Torrent DarkPulse WaterShuriken IceBeam Protect\n' +
    'Hitmontop Intimidate FakeOut CloseCombat WideGuard Protect\n' +
    'Mismagius Levitate ShadowBall MysticalFire DazzlingGleam Protect\n' +
    'Oranguru Telepathy Psychic FoulPlay TrickRoom Protect\n' +
    'Samurott Torrent RazorShell AquaJet SacredSword Protect\n' +
    'Tsareena QueenlyMajesty TropKick HighJumpKick HelpingHand Protect');

function shuffle(items, seed) {
    const list = [...items];
    for (let i = list.length - 1; i > 0; i--) {
        seed = (Math.imul(seed,1664525) + 1013904223) >>> 0;
        const j = Math.floor(seed / 4294967296 * (i + 1));
        [list[i],list[j]] = [list[j],list[i]];
    }
    return list;
}

const items = ['SitrusBerry','Leftovers','LifeOrb','FocusSash','LumBerry','CovertCloak',
    'ClearAmulet','RockyHelmet','SafetyGoggles','ShellBell','ExpertBelt','MentalHerb'];

function teams(pool, rounds, seed) {
    const result = [];
    for (let round = 0; round < rounds; round++) {
        const order = shuffle(pool, seed + round * 1337);
        for (let start = 0; start < order.length; start += 6) {
            const held = shuffle(items, seed + result.length * 103);
            result.push(order.slice(start, start + 6).map((p,i) => ({...p, item: held[i],
                moves: shuffle(p.moves, seed + round * 217 + start + i)})));
        }
    }
    return result;
}

function expand(original, count) {
    const old = original.stages[0].teams.slice(0,8).flat();
    const training = [...old, ...additions];
    const held = original.teams.slice(16).flat();
    const previous = new Set(held.map(p => Dex.species.get(p.species).num));
    for (const p of [...training,...reserved]) {
        const species = Dex.species.get(p.species);
        if (!species.exists || previous.has(species.num)) throw Error('invalid or repeated species ' + p.species);
        previous.add(species.num);
    }
    if (training.length !== 96 || reserved.length !== 24) throw Error('unexpected pool size');
    const stages = Array.from({length:count}, (_,i) => teams(training,4,47300 + i * 10000));
    const evaluation = [...original.teams.slice(0,24), ...teams(reserved,2,795301)];
    const validator = new TeamValidator('gen9doublesou');
    const unique = new Set();
    for (const team of [...stages.flat(),...evaluation.slice(16)]) {
        const key = team.map(p => p.species).sort().join();
        if (unique.has(key)) throw Error('duplicate team ' + key);
        unique.add(key);
        const errors = validator.validateTeam(structuredClone(team));
        if (errors) throw Error(errors.join('\n'));
    }
    return {stages,evaluation};
}

module.exports = {expand,shuffle};
