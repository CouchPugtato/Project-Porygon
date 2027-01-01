'use strict';

const { predict } = require('./strategic_value');
const { features } = require('./strategic_features');

function representation(snapshot, encoded) {
    const baseline = snapshot.baseline.concat(snapshot.extra);
    if (encoded && snapshot.embedding?.length !== 128) throw Error('missing transformer embedding');
    return { score: snapshot.score, baseline, extra: encoded ? snapshot.embedding : [] };
}

function trainingExamples(groups, objective) {
    if (!['outcome', 'continuation', 'pairwise'].includes(objective)) throw Error('unknown leaf objective');
    const samples = [];
    for (const { rows, weight } of groups) {
        const leaves = rows.filter(row => row.terminal === undefined);
        const trials = leaves[0]?.outcomes.length;
        for (const [index, leaf] of leaves.entries()) {
            const { outcomes } = leaf;
            if (!trials || outcomes.length !== trials || outcomes.some(score => ![0, 0.5, 1].includes(score)))
                throw Error('invalid matched continuations');
            const snapshot = representation(leaf, true);
            if (objective !== 'pairwise') {
                const target = objective === 'outcome' ? outcomes[0] :
                    outcomes.reduce((sum, outcome) => sum + outcome, 0) / trials;
                samples.push({ snapshot, target, weight });
                continue;
            }
            for (const other of leaves.slice(0, index)) {
                const differences = outcomes.map((score, trial) => score - other.outcomes[trial]);
                const decisive = differences.filter(difference => difference !== 0);
                if (!decisive.length) continue;
                const target = decisive.filter(difference => difference > 0).length / decisive.length;
                const pairWeight = weight * decisive.length / trials;
                samples.push({ snapshot, target, weight: pairWeight },
                    { snapshot: representation(other, true), target: 1 - target, weight: pairWeight });
            }
        }
    }
    return samples;
}

function evaluateLeaf(model, snapshot, blend = 1) {
    if (!(blend >= 0 && blend <= 1)) throw Error('invalid leaf blend');
    const adjusted = predict(model, representation(snapshot, model.kind === 'matchup'));
    if (!Number.isFinite(adjusted)) throw Error('invalid leaf value');
    return snapshot.score + blend * (adjusted - snapshot.score);
}

async function scoreView(view, network, model, encoder, blend) {
    const snapshot = features(view, network);
    if (model.kind === 'matchup') snapshot.embedding = (await encoder.read(view)).embedding;
    return evaluateLeaf(model, snapshot, blend);
}

module.exports = { trainingExamples, evaluateLeaf, scoreView };
