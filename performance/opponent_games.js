'use strict';

const fs = require('node:fs/promises');
const os = require('node:os');
const { load, player } = require('./champions');
const { start } = require('./forecast_player');
const { freeze } = require('./matched_scale');
const { parallel, resources, adaptiveWidth, bounds } = require('./scheduler');
const { acquireRunLock, inferenceSeed } = require('../tools/counterfactual_rollout');
const { digest, publish, read } = require('../tools/entity_trial');
const { hashFile } = require('../tools/tactical_teacher_smoke');
const { canonical } = require('./expanded_actions');

const gamesDirectory = 'models/diagnostics/run_0582_opponent_games';
const modes = ['raw', 'defense', 'forecast', 'champion'];
const splits = { train: 360, validation: 120, confirmation: 120 };
function assignment(gameIndex) {
    if (!Number.isInteger(gameIndex) || gameIndex < 0 || gameIndex >= 600) throw Error('unknown game');
    return {
        i: gameIndex,
        seed: 820000000 + gameIndex * 100,
        lane: gameIndex % 3,
        side: Math.floor(gameIndex / 12) % 2,
        mode: modes[Math.floor(gameIndex / 3) % 4],
        split: gameIndex < 360 ? 'train' : gameIndex < 480 ? 'validation' : 'confirmation',
    };
}

function capture(agent, isObserver) {
    const createPlayer = agent.player.bind(agent);
    const rows = new Map();
    agent.player = (...args) => {
        const actor = createPlayer(...args);
        const log = [];
        let request,
            turn = 0;
        return {
            ...actor,
            send(message) {
                if (message.type === 'event') {
                    const line = message.line;
                    if (line.startsWith('|turn|')) turn = Number(line.slice(6));
                    if (isObserver) log.push(line.startsWith('|t:|') ? '|t:|' : line);
                }
                if (message.type === 'request') request = message.payload;
                if (message.type === 'decision_accepted' && turn && request?.active && !request.forceSwitch) {
                    const view = {
                        side: request.side.id,
                        turn,
                        phase: 'move',
                        ended: false,
                        winner: null,
                        request,
                        log: log.slice(),
                    };
                    rows.set(
                        turn,
                        isObserver ? { view, command: message.command } : { request, command: message.command }
                    );
                }
                actor.send(message);
            },
        };
    };
    return rows;
}

function team(request) {
    return digest(request.side.pokemon.map((pokemon) => pokemon.details.split(',')[0]).sort());
}

async function collect(context, draw, check) {
    const { ctx: battleContext } = context;
    const { seed, lane, side, mode } = draw;
    const parent = battleContext.parents[lane];
    const observerAgent = await start(parent, draw.i % 2 ? 'forecast' : 'defense', battleContext.data);
    let opponent;
    try {
        opponent =
            mode === 'champion'
                ? await player(context, lane, inferenceSeed(seed, 0, 8), check)
                : await start(parent, mode, battleContext.data);
        const observations = capture(observerAgent, true),
            opponentDecisions = capture(opponent, false);
        await observerAgent.game(0, null, 'native', seed, side, 'historical', opponent);
        const turns = [...observations.keys()].filter((turn) => opponentDecisions.has(turn));
        if (!turns.length) throw Error('missing simultaneous decisions');
        const [firstTurn] = turns;
        const teams = [
            team(observations.get(firstTurn).view.request),
            team(opponentDecisions.get(firstTurn).request),
        ];
        const rows = [];
        for (const [phaseIndex, group] of [
            turns.filter((turn) => turn <= 3),
            turns.filter((turn) => turn >= 4 && turn <= 7),
            turns.filter((turn) => turn >= 8),
        ].entries()) {
            if (!group.length) continue;
            const turn = group[inferenceSeed(seed, phaseIndex, 7) % group.length];
            const { view, command } = observations.get(turn);
            const truth = opponentDecisions.get(turn);
            if (view.side === truth.request.side.id || !canonical(command))
                throw Error('invalid decision perspective');
            rows.push({ view, command, truth });
        }
        return { teams, rows };
    } finally {
        await Promise.all([observerAgent.close(), opponent?.close()]);
    }
}

async function stage(directory, collectionId, draws, work, concurrency = require('./throughput.json').collectionWorkers) {
    bounds(concurrency, 12, 'collection workers');
    await fs.mkdir(directory, { recursive: true });
    const lock = await acquireRunLock(directory);
    const startedAt = Date.now();
    let completed = 0,
        newGames = 0;
    try {
        if (new Set(draws.map(draw => draw.i)).size !== draws.length ||
            draws.some(draw => !Number.isSafeInteger(draw.i) || draw.i < 0)) throw Error('invalid collection indices');
        const groupSize = Math.min(6, Math.max(1, Math.floor(draws.length / concurrency)));
        const jobs = Array.from({ length: Math.ceil(draws.length / groupSize) }, (_, blockIndex) =>
            draws.slice(blockIndex * groupSize, (blockIndex + 1) * groupSize)
        );
        const options = require('./throughput.json');
        const limits = await resources(options);
        limits.adaptive = adaptiveWidth(concurrency, options);
        const blocks = await parallel(
            jobs,
            concurrency,
            limits,
            startedAt + 6900000,
            async (group, lane) => {
                async function check() {
                    await lane.check();
                    if (os.freemem() < limits.reserve) throw Error('memory reserve exhausted');
                }
                const results = [];
                for (const draw of group) {
                    const file = directory + '/' + draw.i + '.json';
                    const saved = await fs.readFile(file, 'utf8').catch(error => {
                        if (error.code !== 'ENOENT') throw error;
                        return null;
                    });
                    let game;
                    if (saved === null) {
                        await check();
                        game = { id: collectionId, draw, result: await work(draw, check, lane.slot) };
                        await publish(file, game);
                        newGames++;
                    } else {
                        const record = JSON.parse(saved);
                        if (!record || digest(record.state) !== record.checksum) throw Error('invalid record ' + file);
                        game = record.state;
                    }
                    if (game.id !== collectionId || digest(game.draw) !== digest(draw))
                        throw Error('wrong game or collection');
                    results.push(game);
                    if (++completed % 24 === 0 || completed === draws.length) {
                        const elapsed = (Date.now() - startedAt) / 1000;
                        console.log(
                            completed + '/' + draws.length,
                            Math.round(elapsed) + 's',
                            'eta',
                            newGames
                                ? Math.round((elapsed * (draws.length - completed)) / newGames) + 's'
                                : 'pending'
                        );
                    }
                }
                return results;
            }
        );
        return blocks.flat();
    } finally {
        await lock.release();
    }
}

async function main() {
    const context = await load('run_0577');
    const draws = Array.from({ length: 600 }, (_, gameIndex) => assignment(gameIndex));
    const saved = await read(gamesDirectory + '/report.json');
    const currentId = digest([context.ctx.id, context.policy.id, draws, await hashFile(__filename)]);
    if (saved && (digest(saved.state) !== saved.checksum || saved.state.context !== context.ctx.id ||
        saved.state.champion !== context.policy.id)) throw Error('incompatible opponent collection');
    const collectionId = saved?.state.id ?? currentId;
    const games = await stage(gamesDirectory, collectionId, draws, (draw, check) => {
        if (collectionId !== currentId) throw Error('missing archived game ' + draw.i);
        return collect(context, draw, check);
    });
    const teams = new Set();
    const counts = { train: 0, validation: 0, confirmation: 0 };
    for (const { draw, result } of games) {
        for (const key of result.teams) {
            if (teams.has(key)) throw Error('repeated team in collection');
            teams.add(key);
        }
        counts[draw.split] += result.rows.length;
    }
    const report = {
        id: collectionId,
        context: context.ctx.id,
        champion: context.policy.id,
        splits,
        teams: teams.size,
        counts,
    };
    await freeze(gamesDirectory + '/report.json', report);
    console.log(report);
}
if (require.main === module)
    main().catch((error) => {
        console.error(error.stack.slice(0, 950));
        process.exitCode = 1;
    });
module.exports = { dir: gamesDirectory, assignment, stage, team };
