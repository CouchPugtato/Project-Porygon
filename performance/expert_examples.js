'use strict';

const { createHash } = require('node:crypto');
const { digest } = require('../tools/entity_trial');

function splitFor(roster) {
    const bucket = parseInt(digest(['expert split 1', roster]).slice(0, 8), 16) % 10;
    return bucket < 8 ? 0 : bucket - 7;
}

function teacherTarget(position, audit, budget) {
    const review = audit.reviews?.[budget];
    if (position.phase === 'switch') {
        return { alternative: position.commands[1], probability: 0, weight: 0.25 };
    }
    if (position.played !== audit.played || !review || !Number.isFinite(review.difference) ||
        !position.commands.includes(audit.alternative) || position.played === audit.alternative)
        throw Error('invalid teacher proposal');
    const margin = review.difference - 0.05;
    const probability = 1 / (1 + Math.exp(-margin / 0.04));
    return { alternative: audit.alternative, probability, weight: 0.25 + 0.75 * Math.abs(2 * probability - 1) };
}

function verifiedChange(row) {
    return row.target.probability >= 0.5 && row.checks.length === 2 &&
        row.checks.every(gain => Number.isFinite(gain) && gain > 0);
}

function weightedSample(row) {
    if (row.split !== 0 || verifiedChange(row)) return row;
    return { ...row, target: { ...row.target, weight: row.target.weight / 3 } };
}

function encode(row, index) {
    const { position, target, outcome, verification, split } = row;
    const { view, played, commands, actions } = position;
    const incumbent = commands.indexOf(played);
    const alternative = commands.indexOf(target.alternative);
    if (incumbent < 0 || alternative < 0 || alternative === incumbent || commands.length !== actions.length)
        throw Error('missing legal teaching pair');
    if (![0, 1, 2].includes(split) || ![0, 0.5, 1].includes(outcome) ||
        !(target.weight > 0 && target.weight <= 1 && target.probability >= 0 && target.probability <= 1))
        throw Error('invalid teaching sample');
    if (position.phase !== 'switch' && !verification) throw Error('missing independent continuation');
    const messages = [];
    const append = (type, data) => messages.push(JSON.stringify({ type, battle_id: 'expert-' + index, ...data }));
    append('battle_start', { format: 'gen9randomdoublesbattle', is_doubles: true });
    let sequence = 0;
    for (const line of view.log) if (line) append('event', { line, seq: ++sequence });
    const request = ++sequence;
    append('request', { request_id: request, payload: view.request });
    const [action, action2] = actions[incumbent];
    append('decision_accepted', { request_id: request, command: played, action, action2 });
    append('terminal', { result: 'draw', reward: 0 });
    append('battle_end', {});
    const label = [index, split, Number(Boolean(verification)), target.probability, target.weight, outcome,
        verification?.continuation ?? outcome, verification?.gain ?? 0, ...actions[alternative], target.alternative];
    return { replay: messages.join('\n') + '\n', label: label.join(' ') + '\n' };
}

async function writeDataset(rows, replay, labels) {
    const fingerprints = [createHash('sha256'), createHash('sha256')];
    const counts = [0, 0, 0];
    const positions = new Set();
    let index = 0;
    for await (const row of rows) {
        const identity = digest(row.position.view);
        if (positions.has(identity) || splitFor(row.roster) !== row.split) throw Error('duplicate or misassigned position');
        positions.add(identity);
        const sample = encode(row, index++);
        counts[row.split]++;
        await replay.writeFile(sample.replay);
        await labels.writeFile(sample.label);
        fingerprints[0].update(sample.replay);
        fingerprints[1].update(sample.label);
    }
    if (index > 16384 || counts.some(count => !count)) throw Error('unsupported dataset size or empty split');
    await Promise.all([replay.sync(), labels.sync()]);
    return { counts, hashes: fingerprints.map(hash => hash.digest('hex')) };
}

module.exports = { splitFor, teacherTarget, verifiedChange, weightedSample, encode, writeDataset };
