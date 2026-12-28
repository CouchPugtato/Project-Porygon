'use strict';

const { estimate } = require('./rollout_report');

const logistic = logOdds => 1 / (1 + Math.exp(-logOdds));
const logit = probability => Math.log(Math.max(1e-6, probability) / Math.max(1e-6, 1 - probability));

function matchupAdjustment(extra) {
    const [unique, exposed, expendable, reserve, best, strength, safety, pressure, coverage] = extra;
    return 0.08 * unique - 0.16 * exposed + 0.025 * expendable + 0.12 * reserve + 0.2 * best +
        0.3 * strength + 0.1 * safety + 0.15 * pressure + 0.12 * coverage;
}

function vector(snapshot, kind) {
    return kind === 'refit' ? snapshot.baseline : snapshot.baseline.concat(snapshot.extra);
}

function normalize(model, snapshot) {
    const inputs = vector(snapshot, model.kind);
    if (inputs.length !== model.mean.length) throw Error('inconsistent position features');
    return inputs.map((input, index) =>
        Math.max(-4, Math.min(4, (input - model.mean[index]) * model.scale[index]))).concat(1);
}

function residual(coefficients, inputs) {
    let adjustment = 0;
    for (let index = 0; index < coefficients.length; index++) adjustment += inputs[index] * coefficients[index];
    return adjustment;
}

function predict(model, snapshot) {
    if (!model) return snapshot.score;
    const offset = logit(snapshot.score);
    if (model.kind === 'heuristic') {
        const advantage = matchupAdjustment(snapshot.extra) - matchupAdjustment(snapshot.extra.slice(9));
        return logistic(offset + advantage);
    }
    const adjustment = residual(model.coefficients, normalize(model, snapshot));
    return logistic(offset + Math.max(-1.5, Math.min(1.5, adjustment)));
}

function examples(decisions) {
    const samples = [];
    for (const { reference } of decisions) {
        const { root, outcome, confirmation } = reference;
        samples.push({ snapshot: root, target: outcome, weight: 0.25 });
        if (!confirmation) continue;
        for (const panel of confirmation) for (const row of panel.rows) {
            row.snapshots.forEach((snapshot, index) => {
                if (snapshot) samples.push({ snapshot, target: row.scores[index], weight: row.weight / 4 });
            });
        }
    }
    return samples;
}

function train(decisions, kind, penalty) {
    const samples = examples(decisions);
    const mean = vector(samples[0].snapshot, kind).map(() => 0);
    const scale = mean.slice();
    const total = samples.reduce((sum, sample) => sum + sample.weight, 0);
    for (const sample of samples) {
        const inputs = vector(sample.snapshot, kind);
        inputs.forEach((input, index) => {
            mean[index] += sample.weight * input / total;
            scale[index] += sample.weight * input * input / total;
        });
    }
    for (let index = 0; index < scale.length; index++)
        scale[index] = 1 / Math.sqrt(Math.max(0.01, scale[index] - mean[index] ** 2));
    const coefficients = mean.map(() => 0).concat(0);
    const model = { kind, penalty, mean, scale, coefficients };
    const encoded = samples.map(sample => ({ ...sample, inputs: normalize(model, sample.snapshot),
        offset: logit(sample.snapshot.score) }));
    for (let step = 0; step < 60; step++) {
        const gradient = coefficients.map(coefficient => penalty * coefficient);
        for (const { inputs, offset, target, weight } of encoded) {
            const error = weight * (logistic(offset + residual(coefficients, inputs)) - target) / total;
            for (let index = 0; index < inputs.length; index++) gradient[index] += error * inputs[index];
        }
        for (let index = 0; index < coefficients.length; index++) coefficients[index] -= 0.15 * gradient[index];
    }
    if (!coefficients.every(Number.isFinite)) throw Error('invalid value fit');
    return model;
}

function losses(model, reference) {
    const root = (predict(model, reference.root) - reference.outcome) ** 2;
    if (reference.invalid) return { root };
    let leaf = 0, weight = 0, pair = 0;
    for (const panel of reference.confirmation) {
        let difference = 0;
        for (const row of panel.rows) {
            const predictions = row.snapshots.map((snapshot, index) => {
                if (!snapshot) return row.scores[index];
                const prediction = predict(model, snapshot);
                leaf += row.weight * (prediction - row.scores[index]) ** 2;
                weight += row.weight;
                return prediction;
            });
            difference += row.weight * (predictions[1] - predictions[0]);
        }
        pair += (difference - panel.gain) ** 2 / 2;
    }
    return { root, leaf: weight ? leaf / weight : undefined, pair };
}

function metrics(model, rows) {
    const errors = rows.map(({ reference }) => losses(model, reference));
    const result = {};
    for (const name of ['root', 'leaf', 'pair']) {
        result[name] = estimate(errors.map(row => row[name]).filter(Number.isFinite));
    }
    return result;
}

function compare(model, rows) {
    const result = {};
    const comparisons = rows.map(({ reference }) => ({
        baseline: losses(null, reference), candidate: losses(model, reference)
    }));
    for (const metric of ['root', 'leaf', 'pair']) {
        result[metric] = estimate(comparisons.map(row => row.candidate[metric] - row.baseline[metric])
            .filter(Number.isFinite));
    }
    return result;
}

module.exports = { predict, train, metrics, compare, examples };
