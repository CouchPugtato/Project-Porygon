'use strict';

const { profile, options, predict, draw, evidence, weights } = require('./opponent_policy');
const { inferenceSeed } = require('../tools/counterfactual_rollout');
const { unresolved } = require('./priority_search');
const { InvalidBranch } = require('./rollout_pair');
const { verified } = require('./native');
const { digest } = require('../tools/entity_trial');
const { hashFile } = require('../tools/tactical_teacher_smoke');

async function loadForecast(context, baseline, plan) {
    const { dir: samplesDirectory } = require('./opponent_samples');
    const source = await verified(samplesDirectory + '/report.json');
    const candidate = await verified(samplesDirectory + '/candidate.json');
    const fitReport = await verified(samplesDirectory + '/fit.json');
    const policyHash = await hashFile(require.resolve('./opponent_policy'));
    const trainerHash = await hashFile(require.resolve('./opponent_fit'));
    const fitHash = digest(fitReport);
    const originalFit =
        fitHash === '8b1d36b591a75783f0c9d43468777d39203c64f56c6d5721e64ed32a92fb3466' &&
        policyHash === '873bda7a40de934e89bf89eec976496ec5ce9bfec830cc2553cf6190722a1a22' &&
        trainerHash === 'ad3ad27ab64e66ea6f102d3395190b4d3ee26e7e936be95275dc6df2900c372c';
    const sameSources = source.policyHash === policyHash && candidate.trainer === trainerHash;
    if (
        source.source.context !== context ||
        source.source.champion !== baseline.id ||
        (!sameSources && !originalFit) ||
        candidate.source !== digest(source) ||
        fitReport.candidate !== digest(candidate) ||
        !fitReport.passed ||
        !candidate.validation.passed ||
        !fitReport.confirmation.passed
    )
        throw Error('unverified opponent forecast');
    plan.forecast = { fit: fitHash, implementation: await hashFile(__filename) };
    return { model: candidate.model, prior: source.prior };
}

function panel(view, worlds, settings, record) {
    const { model, prior } = settings.opponent;
    const mode = settings.replyMode;
    const history = profile(view);
    const worldWeights = model.strength
        ? weights(worlds, evidence(view, history, worlds, prior), model.strength)
        : worlds.map((world) => world.weight);
    let totalUncertainty = 0,
        forecastCount = 0;
    function response(worldIndex, seed) {
        // reuse the sampled reply across competing commands
        let cachedReply;
        return (board, request, message, data) => {
            if (cachedReply) {
                const current = cachedReply.optionIndex < 0 ? message : message.options[cachedReply.optionIndex];
                if (current?.command !== cachedReply.command) throw new InvalidBranch('different sampled reply');
                return cachedReply.optionIndex;
            }
            const actions = options(board, request, message, data, history, worldIndex, seed);
            const learnedFraction = mode === 'mixed' ? model.mix * 0.5 : model.mix;
            const probabilities = predict(actions, model, learnedFraction);
            const replyUncertainty = 1 - Math.max(...probabilities);
            totalUncertainty += replyUncertainty;
            forecastCount++;
            record.forecasts = (record.forecasts ?? 0) + 1;
            record.uncertainty = (record.uncertainty ?? 0) + replyUncertainty;
            let optionIndex = draw(actions, probabilities, inferenceSeed(seed, 0, 31) / 2147483648);
            if (mode === 'risk' && worldIndex % 4 === 1 && replyUncertainty > 0.35) {
                const attackFeatureIndex = 2;
                const threat = actions.find(
                    ({ x: features }, actionIndex) =>
                        features[attackFeatureIndex] && probabilities[actionIndex] >= 0.05
                );
                if (threat) {
                    optionIndex = threat.i;
                    record.threats = (record.threats ?? 0) + 1;
                }
            }
            cachedReply = {
                optionIndex,
                command: (optionIndex < 0 ? message : message.options[optionIndex]).command,
            };
            return optionIndex;
        };
    }
    return {
        mass: worldWeights,
        response,
        extra: (rows) =>
            mode === 'risk' && forecastCount && totalUncertainty / forecastCount > 0.35 && unresolved(rows) ? 2 : 0,
    };
}

module.exports = { loadForecast, panel };
