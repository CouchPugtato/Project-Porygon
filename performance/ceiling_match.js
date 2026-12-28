'use strict';

const sim = require('../external/pokemon-showdown/dist/sim');
const { isDeepStrictEqual } = require('node:util');
const { setTimeout: delay } = require('node:timers/promises');
const { FORMAT, playerObservation, restorePosition } = require('../tools/position_simulator');
const { playGame, battleSeeds, hashFile } = require('../tools/tactical_teacher_smoke');
const { inferenceSeed, verifiedChoiceDisclosure } = require('../tools/counterfactual_rollout');
const { digest } = require('../tools/entity_trial');
const { canonical } = require('./expanded_actions');
const { load, player } = require('./champions');
const { pairedSeed } = require('./resident');
const { stage } = require('./opponent_games');
const { estimate } = require('./rollout_report');
const { freeze } = require('./matched_scale');
const { recorder, teams, scope } = require('./ceiling_positions');
const { committed } = require('./ceiling_state');
const { InvalidBranch } = require('./rollout_pair');

const draws = Array.from({ length: 192 }, (_, index) => ({
    i: index, lane: Math.floor(index / 2) % 3, seat: index % 2, seed: 1620000000 + Math.floor(index / 2) * 100
}));

function attach(agent, mode, stream, turns, stats) {
    const participant = agent.player.bind(agent);
    agent.player = (...args) => {
        const live = participant(...args);
        const observe = live.observeRequest;
        live.observeRequest = async request => {
            if (request.active && !request.wait && !request.forceSwitch) {
                const battle = stream().battle;
                const enemy = battle.getSide(request.side.id).foe;
                const deadline = Date.now() + 20000;
                while (enemy.requestState && !enemy.isChoiceDone()) {
                    if (Date.now() >= deadline) throw Error('opponent commitment timed out');
                    await delay(2);
                }
            }
            return observe(request);
        };
        return live;
    };
    const cache = new Map();
    for (const runner of agent.runners) {
        const matched = runner.matched.bind(runner);
        runner.matched = async (world, row, ...args) => {
            const { view } = row;
            const saved = turns.get(view.turn);
            const response = saved?.commands[view.side === 'p1' ? 'p2' : 'p1'];
            if (!response || mode === 'public') return matched(world, row, ...args);
            if (!cache.has(view.turn)) {
                const battle = restorePosition(saved.snapshot, { mode: 'sample', seed: [1, 2, 3, 4] });
                try {
                    if (!isDeepStrictEqual(playerObservation(battle, view.side), view)) {
                        stats.skipped++;
                        return matched(world, row, ...args);
                    }
                    const state = JSON.parse(saved.snapshot.state_json);
                    state.strictChoices = true;
                    cache.set(view.turn, { ...saved.snapshot, state_json: JSON.stringify(state) });
                } finally { battle.destroy(); }
            }
            const original = runner.response;
            if (mode === 'committed') runner.response = committed(response);
            try {
                const result = await matched({ ...world, position: cache.get(view.turn) }, row, ...args);
                if (mode === 'committed' && canonical(result.reply) !== canonical(response))
                    throw Error('opponent changed its committed action');
                stats.applied++;
                return result;
            } catch (error) {
                if (!(error instanceof InvalidBranch)) throw error;
                stats.unavailable++;
                runner.response = original;
                return matched(world, row, ...args);
            } finally { runner.response = original; }
        };
    }
}

async function play(context, mode, draw, check) {
    const { seed, lane, seat } = draw;
    const candidate = await player(context, lane, inferenceSeed(seed, 0, 5), check);
    let control, stream;
    try {
        control = await player(context, lane, inferenceSeed(seed, 0, 5), check);
        const stats = { applied: 0, unavailable: 0, skipped: 0 };
        const turns = new Map();
        class LocalBattle extends recorder(turns) {
            constructor() { super(); stream = this; }
        }
        attach(candidate, mode, () => stream, turns, stats);
        const game = await playGame({ ...sim, BattleStream: LocalBattle },
            { seed, format: FORMAT, tactical_teacher: false, battle_timeout_seconds: 90 }, seat, {
                opponent: 'historical', matchedTeams: true, teams: teams(battleSeeds(seed, 0, true)),
                agentFactory: () => [0, 1].map(index => (index === seat ? candidate : control).player(0, pairedSeed(seed, index)))
            });
        if (game.status !== 'completed' || !game.choice_rejections.every(verifiedChoiceDisclosure))
            throw Error(game.error ?? 'invalid diagnostic battle');
        return { ...stats, scope, trainingEligible: false, score: (1 + game.result.reward) / 2,
            deadlines: [...candidate.records, ...control.records].filter(record => record.reason === 'deadline').length };
    } finally { await Promise.all([candidate.close(), control?.close()]); }
}

async function run(mode, count) {
    if (!['public', 'exact', 'committed'].includes(mode) || !Number.isInteger(count) ||
        count < 2 || count > draws.length || count % 2) throw Error('invalid diagnostic matchup');
    const context = await load('run_0591');
    const path = 'scratch/run_0601_ceiling_match/' + mode;
    const identity = digest([mode, context.policy.id, draws, ...await Promise.all([__filename,
        require.resolve('./ceiling_positions'), require.resolve('./ceiling_state')].map(hashFile))]);
    const rows = await stage(path, identity, draws.slice(0, count), (draw, check) => play(context, mode, draw, check));
    const pairs = [];
    for (let index = 0; index < count; index += 2) pairs.push((rows[index].result.score + rows[index + 1].result.score) / 2);
    const total = key => rows.reduce((sum, row) => sum + row.result[key], 0);
    const report = { identity, mode, count, scope, trainingEligible: false, score: estimate(pairs),
        applied: total('applied'), unavailable: total('unavailable'), skipped: total('skipped'), deadlines: total('deadlines') };
    await freeze(path + '/report_' + count + '.json', report);
    console.log(report);
}

if (require.main === module) run(process.argv[2], Number(process.argv[3] ?? 192)).catch(error => {
    console.error(error); process.exitCode = 1;
});
module.exports = { draws, run };
