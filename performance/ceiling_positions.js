'use strict';

const sim = require('../external/pokemon-showdown/dist/sim');
const { capturePosition, pendingSides, FORMAT } = require('../tools/position_simulator');
const { battleSeeds, playGame, hashFile } = require('../tools/tactical_teacher_smoke');
const { inferenceSeed, verifiedChoiceDisclosure } = require('../tools/counterfactual_rollout');
const { digest } = require('../tools/entity_trial');
const { load, player } = require('./champions');
const { pairedSeed } = require('./resident');
const { candidates } = require('./decision_audit');
const { canonical } = require('./expanded_actions');
const { endgame } = require('./reply_mix');
const { stage } = require('./opponent_games');
const { freeze } = require('./matched_scale');

const directory = 'scratch/run_0599_ceiling_private';
const scope = 'diagnostic_only';
const draws = Array.from({ length: 2000 }, (_, index) => ({
    i: index, seed: 1520000000 + index * 100, lane: index % 3,
    phase: ['opening', 'middle', 'late'][Math.floor(index / 3) % 3],
    opponent: ['defense', 'forecast', 'raw', 'champion'][Math.floor(index / 9) % 4],
    seat: Math.floor(index / 36) % 2, split: index < 1200 ? 'development' : index < 1600 ? 'validation' : 'confirmation'
}));

function recorder(turns) {
    return class DiagnosticStream extends sim.BattleStream {
        _writeLine(side, message) {
            if (['p1', 'p2'].includes(side) && this.battle.requestState === 'move') {
                const turn = this.battle.turn;
                if (!turns.has(turn) && pendingSides(this.battle).length === 2)
                    turns.set(turn, { snapshot: capturePosition(this.battle, 'fixture'), commands: {} });
                const saved = turns.get(turn);
                if (saved) saved.commands[side] = message;
            }
            return super._writeLine(side, message);
        }
    };
}

function teams(seeds) {
    return seeds.players.map(seed => sim.Teams.pack(sim.Teams.getGenerator(FORMAT, seed).getTeam({ seed })));
}

async function collect(context, draw, check) {
    const { lane, seed, seat, opponent } = draw;
    const turns = new Map();
    const decisions = [];
    const agent = await player(context, lane, inferenceSeed(seed, 0, 5), check);
    let rival;
    try {
        rival = opponent === 'champion'
            ? await player(context, lane, inferenceSeed(seed, 0, 6), check)
            : await require('./forecast_player').start(context.ctx.parents[lane], opponent, context.ctx.data);
        agent.config.inspect = (view, record) => {
            const message = agent.config.actionMessage;
            if (view.phase !== 'move' || message.options.length < 2) return;
            const phase = endgame(view) ? 'late' : view.turn <= 3 ? 'opening' : 'middle';
            decisions.push({ view, record, phase, message });
        };
        const seeds = battleSeeds(seed, seat, true);
        const game = await playGame({ ...sim, BattleStream: recorder(turns) },
            { seed, format: FORMAT, tactical_teacher: false, battle_timeout_seconds: 60 }, seat, {
                opponent: 'historical', matchedTeams: true, teams: teams(seeds),
                agentFactory: () => [0, 1].map(index => index === seat
                    ? agent.player(0, pairedSeed(seed, seat))
                    : rival.player(0, inferenceSeed(seed, 0, 1) || 1))
            });
        if (game.status !== 'completed' || !game.choice_rejections.every(verifiedChoiceDisclosure))
            throw Error(game.error ?? 'invalid diagnostic game');
        const usable = decisions.filter(({ view, record }) => {
            const saved = turns.get(view.turn);
            return saved?.commands.p1 && saved.commands.p2 &&
                canonical(saved.commands[view.side]) === canonical(record.detail.played);
        });
        const preferred = usable.filter(decision => decision.phase === draw.phase);
        const choices = preferred.length ? preferred : usable;
        if (!choices.length) throw Error('no simultaneous decision');
        const { view, record, phase, message } = choices[inferenceSeed(seed, 0, 7) % choices.length];
        const { snapshot, commands } = turns.get(view.turn);
        const response = commands[view.side === 'p1' ? 'p2' : 'p1'];
        const options = candidates(view, record, message, context.ctx);
        const actions = new Map();
        for (const command of [record.detail.played, ...options.commands, ...options.native])
            if (!actions.has(canonical(command))) actions.set(canonical(command), command);
        return { scope, trainingEligible: false, view, phase, commands: [...actions.values()].slice(0, 8),
            snapshot, response, outcome: game.result.reward, effective: record.update?.effective ?? null };
    } finally {
        await Promise.all([agent.close(), rival?.close()]);
    }
}

async function identity(context) {
    return digest([scope, context.policy.id, context.ctx.id, draws, await hashFile(__filename)]);
}

async function main(count) {
    if (!Number.isInteger(count) || count < 1 || count > draws.length) throw Error('invalid position count');
    const context = await load('run_0591');
    const collection = await identity(context);
    const rows = await stage(directory, collection, draws.slice(0, count), (draw, check) => collect(context, draw, check));
    const phases = Object.fromEntries(Object.entries(Object.groupBy(rows, row => row.result.phase))
        .map(([phase, group]) => [phase, group.length]));
    const report = { scope, trainingEligible: false, collection, count, phases, champion: context.policy.id };
    await freeze(directory + '/report_' + count + '.json', report);
    console.log(report);
}

if (require.main === module) main(Number(process.argv[2] ?? 1000)).catch(error => {
    console.error(error.stack.slice(0, 1400));
    process.exitCode = 1;
});
module.exports = { directory, scope, draws, recorder, teams, identity };
