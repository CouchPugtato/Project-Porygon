'use strict';

const { PRNG } = require('../external/pokemon-showdown/dist/sim/prng');
const { restorePosition, playerObservation, pendingSides, FORMAT } = require('../tools/position_simulator');
const { inferenceSeed, seedTuple } = require('../tools/counterfactual_rollout');
const { Field, decide } = require('./defense');
const { InvalidBranch, choiceReason } = require('./rollout_pair');
const { Resident } = require('./resident');
const { executable } = require('./live_search');

function participant(runner, slot, seed) {
    const agent = runner.worker.player(slot, inferenceSeed(seed, 0, slot) || 1);
    const board = new Field();
    let consumed = 0, sequence = 0;
    const send = (type, payload) => agent.send({ type, battle_id: 'branch', ...payload });
    return {
        async start() {
            await agent.start();
            send('battle_start', { format: FORMAT, is_doubles: true });
        },
        async choose(view, command, response, path) {
            for (const line of view.log.slice(consumed)) {
                if (!line) continue;
                board.event(line);
                send('event', { line, seq: ++sequence });
            }
            consumed = view.log.length;
            const request = ++sequence;
            const key = view.turn * 8 + Number(view.phase === 'switch');
            runner.worker.send('continuation ' + slot + ' ' + (inferenceSeed(seed, key, slot) || 1));
            send('request', { request_id: request, payload: view.request });
            const message = await agent.nextMessage('action');
            let index = -1;
            if (command) {
                index = message.options.findIndex(option => option.command === command);
                if (index < 0 && message.command !== command) throw new InvalidBranch('illegal tree action');
            } else {
                if (typeof response === 'function') index = response(board, view.request, message, runner.data);
                else if (response !== 'raw') index = decide(board, view.request, message, runner.data, response ?? 'defense')?.index ?? -1;
                if (path && view.phase === 'move') index = path.select(view, message, index);
            }
            if (index >= 0) runner.worker.send('pick ' + slot + ' ' + request + ' ' + index);
            const selected = index < 0 ? message : message.options[index];
            const { action, action2 } = selected;
            const finish = accepted => {
                if (!accepted && path && view.phase === 'move' && !command) path.reject();
                send(accepted ? 'decision_accepted' : 'decision_rejected',
                    { request_id: request, command: selected.command, action, action2 });
            };
            return { command: selected.command, finish };
        },
        async end(reward) {
            send('terminal', { result: reward > 0 ? 'win' : reward < 0 ? 'loss' : 'draw', reward });
            send('battle_end');
            await agent.nextMessage('episode_complete');
        }
    };
}

async function treeBranch(runner, position, side, command, seed, path, futureSeed = seed) {
    const battle = restorePosition(position, { mode: 'sample', seed: seedTuple(seed, 0, 11).split(',').map(Number) });
    try {
        if (!runner.worker) {
            runner.worker = new Resident(runner.model, 2, 'cpu', null, { executable });
            await runner.worker.receive(-1, 'ready');
            runner.worker.send('expanded');
        }
        const players = { p1: participant(runner, 0, seed), p2: participant(runner, 1, seed) };
        await Promise.all(Object.values(players).map(player => player.start()));
        const limit = battle.turn + runner.horizon;
        let previous, reply;
        for (let boundary = 0; boundary < 96; boundary++) {
            if (battle.ended || (battle.turn >= limit && battle.requestState === 'move')) {
                const won = battle.winner === battle.getSide(side).name;
                const reward = battle.ended && battle.winner ? (won ? 1 : -1) : 0;
                const score = battle.ended ? (reward + 1) / 2 : (await runner.leaf.evaluate(playerObservation(battle, side))).score;
                await Promise.all(Object.entries(players).map(([id, player]) => player.end(id === side ? reward : -reward)));
                return { score, reply };
            }
            if (battle.turn !== previous) {
                previous = battle.turn;
                battle.prng = new PRNG(seedTuple(boundary ? futureSeed : seed, previous, 12));
            }
            const pending = pendingSides(battle);
            if (!pending.length) throw new InvalidBranch('missing tree decision');
            const choices = await Promise.all(pending.map(id => players[id].choose(playerObservation(battle, id),
                !boundary && id === side ? command : null, !boundary && id !== side ? runner.response : null,
                id === side ? path : null)));
            for (const [index, id] of pending.entries()) {
                let choice = choices[index];
                for (let attempt = 0; ; attempt++) {
                    try {
                        if (!battle.choose(id, choice.command.replace(/^\/choose\s+/, ''))) throw new InvalidBranch('tree choice rejected');
                        choice.finish(true);
                        if (!boundary && id !== side) reply = choice.command;
                        break;
                    } catch (error) {
                        if ((!boundary && id === side) || attempt >= 2 || !error.message.startsWith('[Unavailable choice]')) throw error;
                        choice.finish(false);
                        choice = await players[id].choose(playerObservation(battle, id));
                    }
                }
            }
        }
        throw new InvalidBranch('tree turn limit');
    } catch (error) {
        await runner.close();
        if (/^\[(Invalid|Unavailable) choice\]/i.test(error.message)) throw new InvalidBranch('tree ' + choiceReason(error.message));
        throw error;
    } finally {
        battle.destroy();
    }
}

module.exports = { treeBranch };
