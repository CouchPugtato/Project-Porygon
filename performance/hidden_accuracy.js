'use strict';

const { Dex } = require('../external/pokemon-showdown/dist/sim');
const { statsFor } = require('./speed_evidence');
const { visibleOpponents } = require('./empirical_beliefs');

function predictionErrors(view, worlds, truth) {
    const members = visibleOpponents(view);
    const errors = [];
    const total = worlds.reduce((sum, world) => sum + world.weight, 0);
    if (!(total > 0)) throw Error('empty prediction');
    function score(kind, actual, choices) {
        if (!actual.length) return;
        const probabilities = new Map(actual.map(id => [id, 0]));
        for (const [index, ids] of choices.entries()) {
            for (const id of new Set(ids)) probabilities.set(id, (probabilities.get(id) ?? 0) + worlds[index].weight / total);
        }
        let loss = 0, best = 0, hits = 0, ties = 0;
        for (const [id, probability] of probabilities) {
            const present = Number(actual.includes(id));
            loss += (present - probability) ** 2;
            if (probability > best) {
                best = probability;
                hits = ties = 0;
            }
            if (probability && probability === best) {
                hits += present;
                ties++;
            }
        }
        const covered = actual.filter(id => probabilities.get(id) > 0).length;
        errors.push({ kind, loss: loss / actual.length, coverage: covered / actual.length,
            confidence: best, hit: ties ? hits / ties : 0 });
    }
    const revealed = new Set(members.map(member => member.species));
    const unseen = team => team.map(set => Dex.toID(set.species)).filter(id => !revealed.has(id));
    score('reserves', unseen(truth), worlds.map(world => unseen(world.sets.map(entry => entry.set))));
    for (const member of members) {
        const actual = truth.find(set => Dex.toID(set.species) === member.species);
        if (!actual) continue;
        const predictions = worlds.map(world => world.sets.find(entry => entry.key === member.key).set);
        const unknown = set => set.moves.filter(move => !member.moves.includes(move));
        score('moves', unknown(actual), predictions.map(unknown));
        if (!member.item?.last_revealed) score('item', [Dex.toID(actual.item)], predictions.map(set => [Dex.toID(set.item)]));
        if (!member.ability) score('ability', [Dex.toID(actual.ability)], predictions.map(set => [Dex.toID(set.ability)]));
        if (!member.tera_type) score('tera', [Dex.toID(actual.teraType)], predictions.map(set => [Dex.toID(set.teraType)]));
        const stats = predictions.map(statsFor);
        for (const [stat, value] of Object.entries(actual.stats)) {
            const predicted = stats.reduce((sum, row, index) => sum + row[stat] * worlds[index].weight, 0) / total;
            errors.push({ kind: stat === 'spe' ? 'speed' : 'stats', loss: Math.abs(predicted - value),
                coverage: Number(stats.some(row => row[stat] === value)) });
        }
    }
    return errors;
}

function summarizeErrors(errors) {
    const mean = rows => rows.reduce((sum, value) => sum + value, 0) / rows.length;
    const result = {};
    for (const [kind, rows] of Object.entries(Object.groupBy(errors, row => row.kind))) {
        const bins = Object.values(Object.groupBy(rows, row => Math.min(9, Math.floor(10 * row.confidence))));
        result[kind] = { count: rows.length, loss: mean(rows.map(row => row.loss)),
            coverage: mean(rows.map(row => row.coverage)), calibration: rows[0].confidence === undefined ? null :
                bins.reduce((sum, bin) => sum + Math.abs(bin.reduce((error, row) => error + row.confidence - row.hit, 0)), 0) / rows.length };
    }
    return result;
}

module.exports = { predictionErrors, summarizeErrors };
