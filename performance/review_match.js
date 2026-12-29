'use strict';

const fs = require('node:fs/promises');
const os = require('node:os');
const { Worker, workerData, parentPort } = require('node:worker_threads');
const { start } = require('./live_search');
const { verified } = require('./native');
const { profile, reliable } = require('./live_trial');
const { on } = require('node:events');
const capacity = require('./throughput.json');
const { resources, parallel, adaptiveWidth, bounds } = require('./scheduler');
const { battleCapacity, interruption } = require('./intervention_trial');
const { schedule, opponentFor, configure, evaluate } = require('./decision_suite');
const { reviewer } = require('./depth_review');
const { root } = require('./decision_audit');
const { validate } = require('./belief_audit');
const { freeze } = require('./matched_scale');
const { inputs } = require('./curve_live');
const { acquireRunLock } = require('../tools/counterfactual_rollout');
const { publish, digest } = require('../tools/entity_trial');
const { resume } = require('../tools/entity_scale');
const { hashFile } = require('../tools/tactical_teacher_smoke');
const champions = require('./champions');

const reviewDirectory = 'models/diagnostics/run_0574_review';
const variants = [
    { width: 5, samples: 4, limit: 3 },
    { width: 8, samples: 4, limit: 3 },
    { width: 8, samples: 8, limit: 2 },
];
const fast = {
    dir: 'models/diagnostics/run_0576_fast_review',
    base: 620000000,
    attempt: 0,
    settings: { width: 8, samples: 4, limit: 2, margin: 0.01, finalists: 1, reuse: true, ms: 1750 },
};
const isolated = { ...fast, dir: 'models/diagnostics/run_0576_isolated_review', isolated: true };
const adaptive = {
    dir: 'models/diagnostics/run_0577_adaptive_review',
    base: fast.base,
    attempt: 1,
    isolated: true,
    settings: { ...fast.settings, limit: 2, endgame: 1, mix: true, diverse: true },
};
const forecasts = ['learned', 'mixed', 'risk'].map((name, attempt) => ({
    name,
    dir: 'models/diagnostics/run_058' + (4 + attempt) + '_' + name + '_reply',
    base: 870000000,
    attempt,
    reference: 'run_0577',
    isolated: true,
    settings: { ...adaptive.settings, replyMode: name },
}));
const strategicTrials = ['breadth', 'matchups', 'matrix'].map((name, attempt) => ({
    name,
    dir: 'models/diagnostics/run_059' + (1 + attempt) + '_' + name + '_review',
    base: 1100000000,
    attempt,
    reference: 'run_0577',
    isolated: true,
    settings: { ...adaptive.settings, strategy: name },
}));
const budgets = ['balanced', 'expanded'].map((name, attempt) => {
    const budget = { opening: 1 + attempt, middle: 1 + attempt, extra: 2 + 2 * attempt };
    return {
        name,
        dir: 'models/diagnostics/run_058' + attempt + '_' + name + '_search_v2',
        base: 680000000,
        attempt,
        reference: 'run_0577',
        isolated: true,
        settings: { ...adaptive.settings, limit: budget.opening + budget.middle, budget },
    };
});

const savedScreens = [
    'b79956aac64a10dd194bc96fd7b9b945150eb99ed596cab41487aaf14c02b5aa',
    'f1403d172facdedd7bf0bc9a01a15c6ce7b0841bea9c9bef22a7f6b01ded0510',
];

async function archivedScreen(trial, draws, plan) {
    const archiveDirectory = trial.dir.replace(/_v2$/, '');
    const file = archiveDirectory + '/plan.json';
    if (
        !(await fs.stat(file).catch((error) => {
            if (error.code !== 'ENOENT') throw error;
        }))
    )
        return null;
    const archivedPlan = await verified(file);
    if (
        digest(archivedPlan) !== savedScreens[trial.attempt] ||
        digest(archivedPlan.trial) !== digest({ ...trial, dir: archiveDirectory }) ||
        archivedPlan.priority !== plan.priority ||
        archivedPlan.champion !== plan.champion ||
        archivedPlan.replies !== plan.replies ||
        digest(archivedPlan.files.slice(1)) !== digest(plan.files.slice(1))
    )
        throw Error('different archived screening policy');
    return { dir: archiveDirectory, id: digest([archivedPlan, champions.archived, draws]) };
}

async function isolatedGames(args, pending, gate, progress) {
    const stopped = new Int32Array(new SharedArrayBuffer(4));
    const workers = [];
    const maximum = args.opponent === 'random' ? capacity.battleWorkers : capacity.searchWorkers;
    const width = Math.min(bounds(maximum, 12, 'battle workers'), pending.length);
    if (!width) return;
    gate.adaptive = adaptiveWidth(width, capacity);
    const launch = (slot, laneIndex) => {
        const worker = new Worker(__filename, { workerData: { ...args, slot, stopped } });
        return battleWorker(worker, laneIndex, args.deadline);
    };
    try {
        await parallel(pending, width, gate, args.deadline, async (group, lane) => {
            const previous = group.state.games.length;
            const slot = lane.slot;
            try {
                for (let attempt = 0; attempt < 2; attempt++) {
                    if (workers[slot]?.laneIndex !== group.laneIndex) {
                        await workers[slot]?.close();
                        workers[slot] = launch(slot, group.laneIndex);
                    }
                    const rows = await workers[slot].play(group);
                    if (rows) {
                        progress(rows, rows.length - previous);
                        return rows;
                    }
                    workers[slot] = null;
                    const saved = await resume(group.file, group.state.id, { games: [] });
                    if (saved.games.length < previous || saved.games.length > group.group.length)
                        throw Error('invalid battle recovery cursor');
                    if (saved.games.length === group.group.length) {
                        progress(saved.games, saved.games.length - previous);
                        return saved.games;
                    }
                    console.log('retrying interrupted group', group.blockIndex, group.laneIndex, saved.games.length);
                    group.state = saved;
                    await lane.check();
                }
                throw Error('battle worker stalled twice');
            } catch (error) {
                Atomics.store(stopped, 0, 1);
                throw error;
            }
        });
    } finally {
        await Promise.allSettled(workers.map(worker => worker?.close()));
    }
}

function battleWorker(worker, laneIndex, deadline, stallMs = 120000) {
    let pending, failure, timer, closing = false;
    const closed = new Promise(resolve => {
        worker.on('error', error => { failure = error; });
        worker.once('exit', code => {
            clearTimeout(timer);
            if (!closing || code) failure ??= Error('battle worker exited unexpectedly');
            closing = true;
            pending?.reject(failure);
            resolve();
        });
    });
    function watch() {
        clearTimeout(timer);
        timer = setTimeout(async () => {
            const stalled = pending;
            pending = null;
            closing = true;
            try {
                await worker.terminate();
                stalled.resolve(null);
            } catch (error) { stalled.reject(error); }
        }, Math.max(1, Math.min(stallMs, deadline - Date.now())));
    }
    worker.on('message', rows => {
        if (!pending) return;
        if (rows === 'saved') return watch();
        clearTimeout(timer);
        pending.resolve(rows);
        pending = null;
    });
    return {
        laneIndex,
        play(group) {
            if (failure) throw failure;
            if (closing || pending) throw Error('battle worker unavailable');
            return new Promise((resolve, reject) => {
                pending = { resolve, reject };
                watch();
                worker.postMessage(group);
            });
        },
        async close() {
            if (!closing && worker.threadId !== -1) {
                closing = true;
                worker.postMessage(null);
                timer = setTimeout(() => worker.terminate(), Math.min(stallMs, 5000));
            }
            await closed;
        }
    };
}

function brief(records) {
    return records.map(
        ({
            ms: elapsedMs,
            turn,
            reason,
            eligible,
            worlds,
            native,
            rollouts,
            reference,
            choice,
            review,
            update,
            changed,
        }) => ({
            ms: elapsedMs,
            turn,
            reason,
            eligible,
            worlds,
            native,
            rollouts,
            reference,
            choice,
            review,
            update: { effective: update?.effective },
            changed,
        })
    );
}

function assess(games, stage, opponent, attempt, base) {
    const score = evaluate(games, stage, opponent, attempt, base);
    const stats = profile(games);
    const control = games.every((game) => game.control.length)
        ? profile(games.map((game) => ({ ...game, records: game.control })))
        : null;
    const reviews = games.flatMap((game) => game.records.map((record) => record.review).filter(Boolean));
    const changed = reviews.filter((review) => review.reason === 'changed').length;
    const reasons = Object.fromEntries(
        Object.entries(Object.groupBy(reviews, (review) => review.reason)).map(([reason, reviewsForReason]) => [
            reason,
            reviewsForReason.length,
        ])
    );
    const meetsRuntimeLimits = (stats) =>
        reliable(stats) && !stats.reasons.deadline && !stats.reasons['invalid branch'] && stats.p95Ms < 1500;
    const valid =
        meetsRuntimeLimits(stats) &&
        (!control || meetsRuntimeLimits(control)) &&
        changed > 0 &&
        games.some((game) => game.checked);
    const advance = valid && (stage === 'screen' ? score.score > 0.5 : stage === 'confirm' && score.clearedDirect);
    return { stats, control, score, changed, reasons, valid, advance };
}

async function run(attempt, stage, opponent = 'champion', trial) {
    if (trial && trial.attempt !== attempt) throw Error('wrong challenger assignment');
    const directory = trial?.dir ?? reviewDirectory;
    const stageDirectory = (trialIndex, stageName, opponentName) =>
        directory + '/' + trialIndex + '_' + stageName + '_' + opponentName;
    const settings = { ...(trial?.settings ?? variants[attempt]) };
    const fixedWork = trial?.fixedWork === true;
    if (fixedWork) settings.ms = 0;
    const draws = schedule(stage, opponent, attempt, trial?.base);
    const qualification = await verified(root + '/confirmation/agreement.json');
    if (!qualification.qualified) throw Error('independent reference has not qualified');
    const context = opponent === 'challenger572' ? await require('./advice_trial').setup() : await inputs(true);
    const files = await Promise.all(
        [
            __filename,
            ...[
                './decision_suite',
                './depth_review',
                './decision_audit',
                './weighted_search',
                './live_search',
                './forecast_player',
                './defense_match',
            ].map((modulePath) => require.resolve(modulePath)),
        ].map(hashFile)
    );
    const plan = {
        variants,
        files,
        reference: digest(qualification),
        champion: context.manifest.reference ?? context.manifest.source.reference,
    };
    const baseline = trial?.reference ? await champions.reference(context, trial.reference) : null;
    if (baseline) {
        plan.previous = plan.champion;
        plan.champion = baseline.id;
        plan.policy = baseline.name;
        plan.priority = await hashFile(require.resolve('./priority_search'));
        plan.registry = await hashFile(require.resolve('./champions'));
    }
    const strategic = settings.strategy ? require('./strategic_search') : null;
    if (strategic) {
        const source = context.manifest.source ?? context.manifest;
        await require('./strategic_check').qualify(digest(source), baseline, settings, plan);
    } else if (settings.replyMode) {
        const source = context.manifest.source ?? context.manifest;
        settings.opponent = await require('./opponent_review').loadForecast(digest(source), baseline, plan);
    } else if (trial?.attempt === 2) {
        const { dir: studentDirectory, sizes } = require('./student_trial');
        if (!sizes.includes(trial.studentCount)) throw Error('unknown student size');
        const source = await verified(studentDirectory + '/plan.json');
        const report = await verified(studentDirectory + '/report_' + trial.studentCount + '.json');
        if (
            source.context !== (context.manifest.source ? digest(context.manifest.source) : context.id) ||
            report.id !== source.id ||
            !report.passed ||
            !report.holdout?.passed ||
            !report.validation?.passed ||
            !report.model
        )
            throw Error('student has no verified holdout');
        settings.student = report.model;
        plan.student = digest(report);
        plan.encoder = await hashFile(require.resolve('./search_student'));
    }
    if (trial) {
        const source = require('./rebuild_trial').dir;
        const audits = await Promise.all(
            ['saved', 'fresh'].map((stage) => verified(source + '/' + stage + '.json'))
        );
        if (
            audits.some(
                (audit, auditIndex) =>
                    audit.count !== [1000, 500][auditIndex] ||
                    audit.regressed ||
                    !(audit.reasons.passed / audit.count >= 0.9)
            )
        )
            throw Error('reconstruction audit unavailable or regressed');
        if (
            audits.some(
                (audit) =>
                    !champions.matches(
                        context.manifest.source ? digest(context.manifest.source) : context.id,
                        audit.context
                    )
            )
        )
            throw Error('different reconstruction context');
        Object.assign(plan, {
            trial,
            audits: audits.map((audit) => digest(audit)),
            scorers: context.manifest.hashes ?? context.manifest.source.hashes,
            replies: await hashFile(require.resolve('./reply_mix')),
        });
    }
    const pool = trial ? { ...context.pool, rebuild: true } : context.pool;
    const archive = !fixedWork && settings.budget && stage === 'screen' ? await archivedScreen(trial, draws, plan) : null;
    if (!fixedWork && settings.budget) plan.screenSource = savedScreens[attempt];
    const target = stageDirectory(attempt, stage, opponent);
    if (fixedWork) plan.offline = await Promise.all(['./offline_search', './strategic_search', './champions']
        .map(name => hashFile(require.resolve(name))));
    plan.capacity = capacity;
    plan.scheduler = await hashFile(require.resolve('./scheduler'));
    const experimentId = digest([plan, context.id, draws]);
    await fs.mkdir(target, { recursive: true });
    const worker = workerData?.stopped ? workerData : null;
    if (worker && worker.id !== experimentId) throw Error('worker source mismatch');
    const lock = worker ? null : await acquireRunLock(directory);
    try {
        if (!worker) await freeze(directory + '/plan.json', plan);
        if (stage !== 'screen') {
            const prior = stage === 'confirm' ? 'screen' : 'confirm';
            const report = await verified(stageDirectory(attempt, prior, 'champion') + '/report.json');
            if (!report.advance || report.protocol !== digest(plan)) throw Error('previous stage did not qualify');
        }
        const gate = await resources(capacity);
        const startedAtMs = Date.now(),
            deadline = worker?.deadline ?? startedAtMs + 6900000;
        const check = async () => {
            if (worker && Atomics.load(worker.stopped, 0)) throw Error('other battle worker failed');
            await battleCapacity(gate.gate, deadline);
            if (os.freemem() < gate.reserve) throw Error(interruption);
        };
        const games = [];
        let computed = 0;
        const total = draws.length;
        const againstChampion = baseline && opponent === 'champion';
        let cached;
        async function release() {
            if (!cached) return;
            const { agent, opponentAgent } = cached;
            cached = null;
            await Promise.all([agent.close(), opponentAgent?.close()]);
        }
        async function playGroup({ blockIndex, laneIndex, group, file, state }, lane) {
            while (state.games.length < group.length) {
                await lane.check();
                if (cached && cached.laneIndex !== laneIndex) await release();
                if (!cached) {
                    const config = { ...context.config, check };
                    const control = { ...context.config, check };
                    if (settings.endgame) config.endgame = require('./reply_mix').endgame;
                    const agent = await start(context.parents[laneIndex], context.data, pool, context.model, config);
                    if (fixedWork) require('./offline_search').configure(config);
                    cached = { laneIndex, config, control, agent };
                    if (strategic) strategic.trackActions(agent, config, settings.valueModel);
                    cached.opponentAgent = await opponentFor(
                        againstChampion ? { ...context, pool: baseline.pool } : context,
                        opponent,
                        laneIndex,
                        control
                    );
                    if (fixedWork) require('./offline_search').configure(control);
                }
                const { config, control, agent, opponentAgent } = cached;
                try {
                    for (let gameIndex = state.games.length; gameIndex < group.length; gameIndex++) {
                        await check();
                        const draw = group[gameIndex];
                        config.seed = draw.search;
                        config.reviewWorlds = null;
                        if (strategic) strategic.beginSearch(context, pool, config, settings);
                        else config.review = reviewer(pool, settings);
                        configure(context, control, draw);
                        if (againstChampion) champions.begin(control, baseline, draw.search);
                        let checked = 0;
                        config.audit = (view, worlds, command) => {
                            if (settings.reuse) config.reviewWorlds = { view, worlds };
                            if (blockIndex === 0 && gameIndex < 2)
                                for (const world of worlds) {
                                    validate(view, world, command);
                                    checked++;
                                }
                        };
                        const startedAt = performance.now();
                        const match = await (draw.reverse ? opponentAgent : agent).game(
                            0,
                            null,
                            'native',
                            draw.seed,
                            draw.index,
                            opponentAgent ? 'historical' : opponent,
                            draw.reverse ? agent : opponentAgent
                        );
                        const score = (1 + match.result.reward * (draw.reverse ? -1 : 1)) / 2;
                        state.games.push({
                            ...draw,
                            checked,
                            seconds: (performance.now() - startedAt) / 1000,
                            score,
                            confirmed: match.choice_rejections.length,
                            records: brief(agent.records),
                            control: brief(opponentAgent?.records ?? []),
                        });
                        await publish(file, state);
                        if (worker) parentPort.postMessage('saved');
                    }
                } catch (error) {
                    if (!error.message.includes(interruption)) throw error;
                    await release();
                }
            }
            return state.games;
        }
        if (worker) {
            try {
                for await (const [group] of on(parentPort, 'message')) {
                    if (!group) break;
                    const active = () => Date.now() < deadline && !Atomics.load(worker.stopped, 0);
                    const wait = async () => {
                        while (active() && os.freemem() < gate.reserve)
                            await new Promise(resolve => setTimeout(resolve, 1000));
                        if (!active() || await gate.gate.waitForCapacity(active) === false)
                            throw Error('battle worker interrupted');
                    };
                    parentPort.postMessage(await playGroup(group, { check: wait }));
                }
            } finally {
                await release();
                parentPort.close();
            }
            return;
        }
        const jobs = Array.from({ length: Math.ceil(total / 24) }, (_, index) => index);
        const pending = [];
        for (const blockIndex of jobs) {
            const batch = draws.slice(24 * blockIndex, 24 * blockIndex + 24);
            for (let laneIndex = 0; laneIndex < 3; laneIndex++) {
                const group = batch.filter((draw) => draw.lane === laneIndex);
                const file = target + '/' + blockIndex + '_' + laneIndex + '.json';
                const state = await resume(file, digest([experimentId, blockIndex, laneIndex]), { games: [] });
                if (archive && !state.games.length) {
                    const prior = await resume(
                        archive.dir +
                            '/' +
                            attempt +
                            '_screen_champion/' +
                            blockIndex +
                            '_' +
                            laneIndex +
                            '.json',
                        digest([archive.id, blockIndex, laneIndex]),
                        { games: [] }
                    );
                    if (prior.games.length) {
                        state.games = prior.games;
                        state.archived = { source: archive.id, count: prior.games.length };
                        await publish(file, state);
                    }
                }
                if (state.games.length === group.length) games.push(...state.games);
                else pending.push({ blockIndex, laneIndex, group, file, state });
            }
        }
        if (games.length) console.log('restored', games.length + '/' + total, 'games');
        function progress(rows, fresh) {
            games.push(...rows);
            computed += fresh;
            if (games.length % 24 === 0 || games.length === total) {
                const elapsed = (Date.now() - startedAtMs) / 1000;
                console.log(games.length + '/' + total, 'elapsed', Math.round(elapsed) + 's',
                    'eta', computed ? Math.round(elapsed * (total - games.length) / computed) + 's' : 'pending');
            }
        }
        const groupLimit = process.env.PORYGON_REVIEW_GROUP_LIMIT;
        if (groupLimit !== undefined) {
            const maximum = bounds(Number(groupLimit), jobs.length * 3, 'review group limit');
            pending.splice(maximum);
        }
        if (trial?.isolated) {
            pending.sort((left, right) => left.laneIndex - right.laneIndex);
            await isolatedGames({ attempt, stage, opponent, trial, id: experimentId, deadline }, pending, gate, progress);
        } else {
            try {
                await parallel(pending, 1, gate, deadline, async (group, lane) => {
                    const previous = group.state.games.length;
                    const rows = await playGroup(group, lane);
                    progress(rows, rows.length - previous);
                });
            } finally { await release(); }
        }
        if (groupLimit !== undefined && games.length < total) {
            console.log('saved', games.length + '/' + total, 'games for resume');
            return;
        }
        games.sort(
            (left, right) => left.index - right.index || left.reverse - right.reverse || left.lane - right.lane
        );
        const report = {
            id: experimentId,
            protocol: digest(plan),
            attempt,
            stage,
            opponent,
            ...assess(games, stage, opponent, attempt, trial?.base),
        };
        if (trial) {
            const rows = games.flatMap((game) => game.records.map((record) => record.review).filter(Boolean));
            if (strategic) {
                const additional = rows.filter((review) => review.strategic);
                const matrices = additional.filter((review) => review.matrixResult);
                report.strategic = {
                    reviews: additional.length,
                    changed: additional.filter((review) => review.reason === 'changed').length,
                    matrices: matrices.length,
                    matrixChanges: matrices.filter((review) => review.reason === 'changed').length,
                    deadlines: additional.filter((review) => review.reason.includes('deadline')).length,
                };
                if (stage !== 'field' && (!report.strategic.changed || (settings.strategy === 'matrix' && !matrices.length)))
                    throw Error('experimental review was inactive');
            }
            if (settings.opponent) {
                const total = (metric) => rows.reduce((sum, review) => sum + (review[metric] ?? 0), 0);
                const count = total('forecasts');
                if (!count) throw Error('no opponent forecasts');
                report.forecasts = {
                    count,
                    uncertainty: total('uncertainty') / count,
                    threats: total('threats'),
                    extra: total('extra'),
                };
            }
            if (settings.budget) {
                const groups = Object.groupBy(rows, (review) => review.plan.phase);
                report.allocation = Object.fromEntries(
                    Object.entries(groups).map(([phase, items]) => [
                        phase,
                        {
                            reviews: items.length,
                            changes: items.filter((review) => review.reason === 'changed').length,
                            extraSamples: items.reduce((sum, review) => sum + (review.extra ?? 0), 0),
                            depths: Object.fromEntries(
                                Object.entries(Object.groupBy(items, (review) => review.plan.depth)).map(
                                    ([depth, depthReviews]) => [depth, depthReviews.length]
                                )
                            ),
                        },
                    ])
                );
            }
            if ((settings.opponent || settings.budget || strategic) && opponent === 'champion') {
                const reviewedEndgame = games.some((game) => game.control.some((record) => record.review?.late));
                if (!reviewedEndgame) throw Error('missing champion reviews');
            }
            const average = (key) =>
                rows.reduce((sum, review) => sum + (review[key] ?? 0), 0) / Math.max(1, rows.length);
            report.review = {
                count: rows.length,
                reused: rows.filter((review) => review.reused).length,
                branches: average('branches'),
                screenMs: average('screenMs'),
                confirmMs: average('confirmMs'),
                elapsedMs: average('elapsedMs'),
            };
        }
        await freeze(target + '/report.json', report);
        console.log(report.score, report.changed, report.reasons, report.stats.p95Ms, report.valid, report.advance);
    } finally {
        await lock?.release();
    }
}
const selected = new Map([
    ['fast', fast],
    ['isolated', isolated],
    ['adaptive', adaptive],
    ...budgets.concat(forecasts, strategicTrials).map((trial) => [trial.name, trial]),
]).get(process.argv[2]);
const trial =
    process.argv[2] === 'student'
        ? {
              dir: 'models/diagnostics/run_0579_student_review',
              attempt: 2,
              base: fast.base,
              isolated: true,
              studentCount: Number(process.argv[5]),
              settings: { ...fast.settings, width: 12, limit: 3 },
          }
        : selected;
if (require.main === module && workerData?.stopped) {
    const { attempt, stage, opponent, trial } = workerData;
    run(attempt, stage, opponent, trial).catch((error) => {
        throw error;
    });
} else if (require.main === module)
    run(trial?.attempt ?? Number(process.argv[2]), process.argv[3], process.argv[4], trial).catch((error) => {
        console.error(error.stack.slice(0, 1500));
        process.exitCode = 1;
    });
module.exports = { battleWorker, assess, variants, run, fast, adaptive, budgets, forecasts, strategicTrials };
