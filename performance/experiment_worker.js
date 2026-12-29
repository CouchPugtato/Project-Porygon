'use strict';

const { on } = require('node:events');
const { parentPort, workerData } = require('node:worker_threads');
const path = require('node:path');
const { mkdir } = require('node:fs/promises');
const { setTimeout: delay } = require('node:timers/promises');
const { digest, read } = require('../tools/entity_trial');
const { inferenceSeed } = require('../tools/counterfactual_rollout');
const { train } = require('./run');
const { load, player, reference } = require('./champions');
const { candidates } = require('./decision_audit');
const { fingerprint } = require('./throughput');

let source, champion, historical;

async function check(trainingBatch = false) {
    const started = Date.now();
    while (true) {
        const signal = Atomics.load(workerData.signal, 0);
        if (signal < 0 || Date.now() >= workerData.deadline) throw Error('queue stopped');
        if (!signal || signal === 2 && trainingBatch !== true) return (Date.now() - started) / 1000;
        await delay(250);
    }
}

async function training(task) {
    const config = { ...workerData.training,
        trainingSeed: task.seed, decisions: task.decisions, backend: task.device ? 'mixed' : 'cpu' };
    source ??= await read(config.source);
    const directory = path.join(workerData.directory, task.key);
    await mkdir(directory, { recursive: true });
    const plan = { config, teams: source.teams, id: task.id, file: name => path.join(directory, name),
        options: { executable: workerData.runtime } };
    const lane = { index: 0, wait: 0, uuid: task.device, async check() {
        parentPort.postMessage('saved');
        return check(true);
    } };
    const parent = source.parents[task.index % source.parents.length];
    const { model, rows } = await train(plan, parent, lane);
    return { model, seed: task.seed, parent: parent.sha256, fingerprint: model.sha256,
        decisions: model.decisions - parent.decisions, games: rows.reduce((total, row) => total + row.games, 0) };
}

async function battle(task) {
    champion ??= await load();
    const pair = Math.floor(task.index / 2);
    const lane = pair % champion.ctx.parents.length;
    const searchSeed = inferenceSeed(task.seed, pair, 4);
    const agent = await player(champion, lane, searchSeed, check, true);
    let opponent;
    try {
        if (task.opponent === 'champion') {
            historical ??= { ctx: champion.ctx, policy: await reference(champion.ctx, 'run_0577') };
            opponent = await player(historical, lane, searchSeed, check, true);
        }
        const moves = [];
        if (task.kind === 'collect') agent.config.inspect = (view, record) => {
            const message = agent.config.actionMessage;
            if (view.phase === 'move' && message.options.length >= 2) moves.push({ view, record, message });
        };
        const match = await agent.game(0, null, 'native', task.seed, task.index,
            opponent ? 'historical' : 'random', opponent);
        const records = agent.records.concat(opponent?.records ?? []);
        if (records.some(record => [record.reason, record.review?.reason].some(reason => reason?.includes('deadline'))))
            throw Error('incomplete offline search');
        const score = (1 + match.result.reward) / 2;
        const result = { seed: task.seed, index: task.index, lane, score, decisions: records.length,
            disclosures: match.choice_rejections.length, games: 1,
            fingerprint: fingerprint(score, agent.records, opponent?.records) };
        if (task.kind === 'collect') {
            if (!moves.length) throw Error('no position with alternatives');
            const { view, record, message } = moves[inferenceSeed(task.seed, task.index, 6) % moves.length];
            result.position = { view, played: record.detail.played, phase: record.detail.phase,
                ...candidates(view, record, message, champion.ctx) };
            if (result.position.commands.length < 2) throw Error('no distinct choices');
            result.fingerprint = digest([result.fingerprint, result.position]);
        }
        return result;
    } finally {
        await Promise.all([agent.close(), opponent?.close()]);
    }
}

async function run() {
    for await (const [task] of on(parentPort, 'message')) {
        if (!task) break;
        await check();
        const result = await (task.kind === 'train' ? training(task) : battle(task));
        parentPort.postMessage(result);
    }
}

run().finally(() => parentPort.close()).catch(error => { throw error; });
