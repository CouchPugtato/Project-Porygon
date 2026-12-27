'use strict';

const { verified } = require('./native');
const { freeze } = require('./matched_scale');
const { assignment } = require('./opponent_games');
const { dir: samplesDirectory } = require('./opponent_samples');
const { flags, predict, distribution, weights } = require('./opponent_policy');
const { estimate } = require('./rollout_report');
const { digest } = require('../tools/entity_trial');
const { hashFile } = require('../tools/tactical_teacher_smoke');

const mean = (values) => values.reduce((sum, value) => sum + value, 0) / values.length;

async function split(source, name) {
    const rows = [];
    for (let gameIndex = 0; gameIndex < 600; gameIndex++) {
        const draw = assignment(gameIndex);
        if (draw.split !== name) continue;
        const game = await verified(samplesDirectory + '/' + gameIndex + '.json');
        if (game.id !== source.id || digest(draw) !== digest(game.draw)) throw Error('unexpected panel');
        for (const panel of game.result.panels) rows.push({ ...panel, game: gameIndex, mode: draw.mode });
    }
    if (!rows.length || rows.length !== source.counts[name]) throw Error('missing observations');
    return rows;
}

// marginal likelihood for each attainable label across all sampled teams
function examples(panel) {
    const slots = panel.actual.split(',');
    const labels = [panel.actual, ...slots];
    return labels.flatMap((label, labelIndex) => {
        if (label === 'pass') return [];
        const sets = panel.worlds
            .map(({ actions, weight }) => ({
                actions,
                weight,
                hits: actions.map(
                    (action) => (labelIndex ? action.command.split(',')[labelIndex - 1] : action.command) === label
                ),
            }))
            .filter((world) => world.hits.includes(true));
        return sets.length ? [{ sets, scale: labelIndex ? 0.25 : 1 }] : [];
    });
}

function gradient(model, example, lossGradient) {
    let likelihood = 0;
    const terms = [];
    for (const { actions, weight, hits } of example.sets) {
        const probabilities = distribution(actions, model);
        const matchProbability = probabilities.reduce(
            (sum, probability, actionIndex) => sum + probability * hits[actionIndex],
            0
        );
        likelihood += weight * matchProbability;
        terms.push({ actions, weight, hits, probabilities, matchProbability });
    }
    for (const { actions, weight, hits, probabilities, matchProbability } of terms) {
        for (const [actionIndex, { x: features }] of actions.entries()) {
            const delta =
                (example.scale * weight * probabilities[actionIndex] * (matchProbability - hits[actionIndex])) /
                (likelihood * model.temperature);
            for (let featureIndex = 0; featureIndex < lossGradient.length; featureIndex++)
                lossGradient[featureIndex] += delta * features[featureIndex];
        }
    }
    return -example.scale * Math.log(likelihood);
}

function fit(rows) {
    const trainingExamples = rows.flatMap(examples);
    if (!trainingExamples.length) throw Error('no attainable labels');
    const { x: firstFeatures } = trainingExamples[0].sets[0].actions[0];
    const coefficients = firstFeatures.map(() => 0);
    const model = { weights: coefficients, temperature: 1 };
    const firstMoment = coefficients.slice();
    const secondMoment = coefficients.slice();
    for (let step = 1; step <= 100; step++) {
        const lossGradient = coefficients.map(() => 0);
        for (const example of trainingExamples) gradient(model, example, lossGradient);
        for (let featureIndex = 0; featureIndex < coefficients.length; featureIndex++) {
            const regularizedGradient =
                lossGradient[featureIndex] / trainingExamples.length + 0.001 * coefficients[featureIndex];
            firstMoment[featureIndex] = 0.9 * firstMoment[featureIndex] + 0.1 * regularizedGradient;
            secondMoment[featureIndex] =
                0.999 * secondMoment[featureIndex] + 0.001 * regularizedGradient * regularizedGradient;
            coefficients[featureIndex] -=
                (0.08 * firstMoment[featureIndex]) /
                (1 - 0.9 ** step) /
                (Math.sqrt(secondMoment[featureIndex] / (1 - 0.999 ** step)) + 1e-8);
        }
    }
    if (!coefficients.every(Number.isFinite)) throw Error('unstable forecast');
    return model;
}

function score(panel, model) {
    const { worlds, actual, hidden, factors } = panel;
    const worldWeights = weights(worlds, factors, model?.strength ?? 0);
    const joint = new Map();
    for (const [worldIndex, { actions }] of worlds.entries()) {
        const probabilities = model
            ? predict(actions, model, model.mix)
            : actions.map((action) => Number(action.base));
        for (const [actionIndex, { command }] of actions.entries()) {
            if (probabilities[actionIndex] > 0)
                joint.set(
                    command,
                    (joint.get(command) ?? 0) + worldWeights[worldIndex] * probabilities[actionIndex]
                );
        }
    }
    const ranked = [...joint].sort((left, right) => right[1] - left[1]);
    const actualProbability = joint.get(actual) ?? 0;
    const metrics = {
        top1: Number(ranked[0][0] === actual),
        top3: Number(ranked.slice(0, 3).some(([command]) => command === actual)),
        confidence: ranked[0][1],
        cappedNll: -Math.log(Math.max(1e-6, actualProbability)),
        unseen: Number(!actualProbability),
        brier:
            1 - 2 * actualProbability + ranked.reduce((sum, [, probability]) => sum + probability * probability, 0),
    };
    const truth = flags(actual);
    const choices = ranked.map(([command, probability]) => ({
        parts: command.split(','),
        events: flags(command),
        probability,
    }));
    for (const [kind, event] of Object.entries(truth)) {
        const eventProbability = choices.reduce((sum, choice) => sum + choice.probability * choice.events[kind], 0);
        metrics[kind + 'Brier'] = (eventProbability - event) ** 2;
        metrics[kind + 'Actual'] = +event;
        metrics[kind + 'Forecast'] = eventProbability;
    }
    for (const [fieldIndex, name] of ['move', 'target'].entries()) {
        const hits = [];
        for (const [slotIndex, part] of actual.split(',').entries()) {
            const label = part.split(' ')[fieldIndex];
            if (part === 'pass' || part.startsWith('switch ') || (fieldIndex && label === '0')) continue;
            const marginal = new Map();
            for (const { parts, probability } of choices) {
                if (parts[slotIndex]?.startsWith('switch ') || !parts[slotIndex] || parts[slotIndex] === 'pass')
                    continue;
                const prediction = parts[slotIndex].split(' ')[fieldIndex];
                marginal.set(prediction, (marginal.get(prediction) ?? 0) + probability);
            }
            hits.push(+([...marginal].sort((left, right) => right[1] - left[1])[0]?.[0] === label));
        }
        if (hits.length) metrics[name + 'Top1'] = mean(hits);
    }
    for (const [attribute, rows] of Object.entries(hidden)) {
        metrics[attribute + 'Match'] = mean(
            rows.map((matches) =>
                worldWeights.reduce((sum, worldWeight, worldIndex) => sum + worldWeight * matches[worldIndex], 0)
            )
        );
    }
    return metrics;
}

function summarize(rows) {
    const metrics = {};
    for (const metric of new Set(rows.flatMap(Object.keys)))
        metrics[metric] = mean(rows.map((row) => row[metric]).filter((value) => value !== undefined));
    const bins = Object.groupBy(rows, (row) => Math.min(9, Math.floor(row.confidence * 10)));
    metrics.ece =
        Object.values(bins).reduce(
            (sum, bin) => sum + Math.abs(bin.reduce((residual, row) => residual + row.confidence - row.top1, 0)),
            0
        ) / rows.length;
    return metrics;
}

function compare(rows, model) {
    const before = rows.map((panel) => score(panel, null));
    const after = rows.map((panel) => score(panel, model));
    const base = summarize(before);
    const forecast = summarize(after);
    const byGame = Object.groupBy(
        rows.map((_panel, turnIndex) => turnIndex),
        (turnIndex) => rows[turnIndex].game
    );
    const delta = estimate(
        Object.values(byGame).map((indices) =>
            mean(indices.map((turnIndex) => after[turnIndex].brier - before[turnIndex].brier))
        )
    );
    const passed = forecast.brier < base.brier && forecast.cappedNll < base.cappedNll && forecast.ece < base.ece;
    return { turns: rows.length, base, forecast, delta, passed };
}

function select(validation, model) {
    let bestLoss = Infinity;
    let bestModel;
    for (const strength of [0, 0.25, 0.5, 1]) {
        for (const temperature of [0.65, 1, 1.5, 2]) {
            for (const mix of [0.25, 0.5, 0.75, 1]) {
                const candidate = { ...model, strength, temperature, mix };
                const loss = mean(validation.map((panel) => score(panel, candidate).brier));
                if (loss < bestLoss) {
                    bestLoss = loss;
                    bestModel = candidate;
                }
            }
        }
    }
    return bestModel;
}

async function main() {
    const source = await verified(samplesDirectory + '/report.json');
    if (source.policyHash !== (await hashFile(require.resolve('./opponent_policy'))))
        throw Error('changed feature extraction');
    const train = await split(source, 'train'),
        validation = await split(source, 'validation');
    const model = select(validation, fit(train));
    const candidate = {
        model,
        source: digest(source),
        trainer: await hashFile(__filename),
        validation: compare(validation, model),
    };
    await freeze(samplesDirectory + '/candidate.json', candidate);
    const confirmation = compare(await split(source, 'confirmation'), model);
    const passed = candidate.validation.passed && confirmation.passed;
    await freeze(samplesDirectory + '/fit.json', { candidate: digest(candidate), confirmation, passed });
    console.log({ model, validation: candidate.validation, confirmation, passed });
}
if (require.main === module)
    main().catch((error) => {
        console.error(error);
        process.exitCode = 1;
    });
module.exports = { fit, score, compare, examples, gradient };
