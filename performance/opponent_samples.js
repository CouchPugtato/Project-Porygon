'use strict';

const { dir: gamesDirectory, assignment, stage } = require('./opponent_games');
const { profile, semantic, options, evidence } = require('./opponent_policy');
const { load } = require('./champions');
const { verified } = require('./native');
const { freeze } = require('./matched_scale');
const { Branches } = require('./live_search');
const { WeightedWorlds } = require('./weighted_worlds');
const { InvalidBranch } = require('./rollout_pair');
const { observeBeliefs } = require('../tools/belief_state');
const { seedTuple, inferenceSeed } = require('../tools/counterfactual_rollout');
const { digest } = require('../tools/entity_trial');
const { hashFile } = require('../tools/tactical_teacher_smoke');
const { toID } = require('../external/pokemon-showdown/dist/sim');

const samplesDirectory = 'models/diagnostics/run_0583_opponent_samples';

async function read(draw, source) {
    const game = await verified(gamesDirectory + '/' + draw.i + '.json');
    if (game.id !== source || digest(game.draw) !== digest(draw)) throw Error('game identity mismatch');
    return game.result.rows;
}

async function rosterPrior(draws, source) {
    const prior = {};
    for (const draw of draws) {
        if (draw.split !== 'train') continue;
        const [firstTurn] = await read(draw, source);
        for (const pokemon of firstTurn.view.request.side.pokemon) {
            const species = toID(pokemon.details.split(',')[0]);
            (prior[species] ??= []).push({
                moves: pokemon.moves,
                item: toID(pokemon.item),
                ability: toID(pokemon.baseAbility),
                tera: toID(pokemon.teraType),
            });
        }
    }
    return prior;
}

function matches(view, requests, truth) {
    const scores = {};
    for (const observedPokemon of observeBeliefs(view).opponent.pokemon) {
        const findPokemon = (request) =>
            request.side.pokemon.find((pokemon) => pokemon.ident === observedPokemon.key);
        const actual = findPokemon(truth),
            sampledPokemon = requests.map(findPokemon);
        if (!actual || sampledPokemon.some((pokemon) => !pokemon)) continue;
        for (const [attribute, known] of [
            ['item', observedPokemon.item?.last_revealed],
            ['baseAbility', observedPokemon.ability],
            ['teraType', observedPokemon.tera_type],
        ]) {
            if (!known && actual[attribute])
                (scores[attribute] ??= []).push(
                    sampledPokemon.map((pokemon) => Number(pokemon[attribute] === actual[attribute]))
                );
        }
        for (const moveId of actual.moves)
            if (!observedPokemon.moves.includes(moveId))
                (scores.moves ??= []).push(sampledPokemon.map((pokemon) => Number(pokemon.moves.includes(moveId))));
    }
    return scores;
}

async function sample(context, draw, rows, prior, check) {
    const runner = new Branches(context.ctx.parents[draw.lane], context.ctx.data);
    runner.horizon = 1;
    const panels = [],
        skipped = {};
    try {
        for (const { view, command, truth } of rows) {
            await check();
            const seed = inferenceSeed(draw.seed, view.turn, 13);
            const beliefs = new WeightedWorlds(context.policy.pool, seedTuple(seed, 0, 8));
            const stats = beliefs.update(view, performance.now() + 2000);
            try {
                if (beliefs.worlds.length !== 8 || stats.effective < 4) throw new InvalidBranch('weak evidence');
                const history = profile(view);
                const factors = evidence(view, history, beliefs.worlds, prior);
                const worlds = [],
                    requests = [];
                for (const [worldIndex, world] of beliefs.worlds.entries()) {
                    const rolloutSeed = inferenceSeed(seed, worldIndex, 9);
                    runner.response = (board, request, message, data) => {
                        const actions = options(board, request, message, data, history, worldIndex, rolloutSeed);
                        requests.push(request);
                        worlds.push({ weight: world.weight, actions });
                        return actions.find((action) => action.base).i;
                    };
                    await runner.branch(world.position, view.side, command, rolloutSeed);
                }
                if (worlds.length !== 8) throw new InvalidBranch('missing reply');
                // hidden labels only after the public forecast is complete
                panels.push({
                    worlds,
                    factors,
                    actual: semantic(truth.request, truth.command),
                    hidden: matches(view, requests, truth.request),
                });
            } catch (error) {
                if (!(error instanceof InvalidBranch)) throw error;
                skipped[error.message] = (skipped[error.message] ?? 0) + 1;
            }
        }
        return { panels, skipped };
    } finally {
        await runner.close();
    }
}

async function main() {
    const context = await load('run_0577');
    const source = await verified(gamesDirectory + '/report.json');
    if (source.context !== context.ctx.id || source.champion !== context.policy.id || source.teams !== 1200)
        throw Error('unexpected source');
    const draws = Array.from({ length: 600 }, (_, gameIndex) => assignment(gameIndex));
    const prior = await rosterPrior(draws, source.id);
    const policyHash = await hashFile(require.resolve('./opponent_policy'));
    const sampleId = digest([source.id, prior, policyHash, await hashFile(__filename)]);
    const rows = await stage(samplesDirectory, sampleId, draws, async (draw, check) =>
        sample(context, draw, await read(draw, source.id), prior, check)
    );
    const counts = {},
        skipped = {};
    for (const { draw, result } of rows) {
        counts[draw.split] = (counts[draw.split] ?? 0) + result.panels.length;
        for (const [reason, count] of Object.entries(result.skipped))
            skipped[reason] = (skipped[reason] ?? 0) + count;
    }
    await freeze(samplesDirectory + '/report.json', { id: sampleId, source, prior, policyHash, counts, skipped });
    console.log({ counts, skipped });
}
if (require.main === module)
    main().catch((error) => {
        console.error(error.stack.slice(0, 950));
        process.exitCode = 1;
    });
module.exports = { dir: samplesDirectory, sample };
