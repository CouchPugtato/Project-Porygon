'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const fsp = fs.promises;
const os = require('node:os');
const path = require('node:path');
const test = require('node:test');

const {
    adaptiveRolloutDecision,
    acquireRunLock,
    appendJsonLineDurably,
    battleFailureReason,
    buildCounterfactualSample,
    choiceRejectionReason,
    trapDisclosureSlots,
    choicesDiffer,
    continuationSeed,
    cpuPercentBetween,
    createResourceGate,
    drivePlayer,
    equalPrefix,
    limitUtf8,
    recoverManifestFromPairFiles,
    seedTuple,
    summarizeCounterfactualSignal,
    summarizeFailureLog,
    writeJsonAtomic,
} = require('./counterfactual_rollout');
const {moveRow} = require('./export_move_semantics');

function sampleAction() {
    return {
        counterfactual: {decision_index: 3, action_rank: 1},
        action: 2,
        action2: 17,
        slot0_has_action: 1,
        slot0_kind: 0,
        slot0_move_index: 2,
        slot0_switch_index: 0,
        slot0_use_tera: 0,
        slot0_target_index: 1,
        slot0_target_mask: 3,
        slot1_has_action: 1,
        slot1_kind: 0,
        slot1_move_index: 3,
        slot1_switch_index: 0,
        slot1_use_tera: 0,
        slot1_target_index: 0,
        slot1_target_mask: 1,
        baseline_value: 0.2,
        behavior_log_prob: -2.3,
        hidden_dim: 3,
        action_semantics: [1, 0, 1],
        hidden_state: [0.1, 0.2, 0.3],
        legal_mask: Array(28).fill(1),
    };
}

test('counterfactual records store the compact recurrent state and intervention', () => {
    const record = buildCounterfactualSample(
        sampleAction(), 'pair-7', 'parent.chk', -1 / 3,
        {returns: [-1, -1, 1], variance: 4 / 3,
            continuationSeeds: ['1,2,3,4', '5,6,7,8', '9,10,11,12'],
            stopReason: 'maximum_reached', preferenceConfidence: 0.5});
    assert.equal(record.type, 'counterfactual_sample');
    assert.equal(record.pair_id, 'pair-7');
    assert.equal(record.action_rank, 1);
    assert.equal(record.decision_index, 3);
    assert.equal(record.action2, 17);
    assert.equal(record.target_value, -1 / 3);
    assert.deepEqual(record.rollout_returns, [-1, -1, 1]);
    assert.equal(record.rollout_count, 3);
    assert.equal(record.continuation_seeds.length, 3);
    assert.equal(record.rollout_stop_reason, 'maximum_reached');
    assert.equal(record.paired_preference_confidence, 0.5);
    assert.deepEqual(record.hidden_state, [0.1, 0.2, 0.3]);
    assert.deepEqual(record.action_semantics, [1, 0, 1]);
    assert.equal(record.legal_mask.length, 28);
});

test('paired-state and action comparisons are strict', () => {
    assert.equal(equalPrefix([1, 2, 9], [1, 2, 8], 2), true);
    assert.equal(equalPrefix([1, 2], [1, 3], 2), false);
    assert.equal(choicesDiffer(
        {action: 1, action2: 15, slot0_target: 0, slot1_target: 1},
        {action: 1, action2: 15, slot0_target: 0, slot1_target: 2}
    ), true);
});

test('manifest recovery keeps complete pairs and skips crash-damaged files', async t => {
    const root = await fsp.mkdtemp(path.join(os.tmpdir(), 'porygon-counterfactual-'));
    t.after(() => fsp.rm(root, {recursive: true, force: true}));
    const pairs = path.join(root, 'pairs');
    await fsp.mkdir(pairs);
    const rank0Action = sampleAction();
    rank0Action.counterfactual.action_rank = 0;
    const rank0 = buildCounterfactualSample(
        rank0Action, 'counterfactual-pair-0', 'parent.chk', 1 / 3,
        {returns: [1, 1, -1], variance: 4 / 3});
    const rank1Action = sampleAction();
    rank1Action.action = 4;
    const rank1 = buildCounterfactualSample(
        rank1Action, 'counterfactual-pair-0', 'parent.chk', -1 / 3,
        {returns: [-1, -1, 1], variance: 4 / 3});
    await fsp.writeFile(
        path.join(pairs, 'pair_000000.jsonl'),
        `${JSON.stringify(rank0)}\n${JSON.stringify(rank1)}\n`
    );
    await fsp.writeFile(path.join(pairs, 'pair_000002.jsonl'), Buffer.alloc(128));

    const options = {
        runName: 'recovery-test', format: 'gen9randomdoublesbattle',
        checkpoint: 'parent.chk', opponentCheckpoint: 'opponent.chk', pairs: 5,
        minRepeatsPerAction: 3, maxRepeatsPerAction: 6, adaptiveRepeatStep: 3,
        adaptiveConfidence: 0.9, requiredActionSemanticDim: 3,
        seed: 7, decisionMin: 0, decisionMax: 7,
        battleTimeoutSeconds: 180,
    };
    const manifest = await recoverManifestFromPairFiles(pairs, options);
    assert.equal(manifest.completed_pairs, 1);
    assert.equal(manifest.schema_version, 7);
    assert.equal(manifest.min_repeats_per_action, 3);
    assert.equal(manifest.max_repeats_per_action, 6);
    assert.equal(manifest.adaptive_repeat_step, 3);
    assert.equal(manifest.action_semantic_dim, 3);
    assert.equal(manifest.retained_branch_battles, 6);
    assert.equal(manifest.action_semantic_dim, 3);
    assert.equal(manifest.retained_branch_battles, 6);
    assert.equal(manifest.attempts, 3);
    assert.equal(manifest.invalid_attempts, 2);
    assert.equal(manifest.rank0_better, 1);
    assert.deepEqual(manifest.pairs[0].rank0_returns, [1, 1, -1]);
    assert.equal(manifest.recovery.unreadable_pair_files, 1);
});

test('atomic JSON writes retain the previous valid document as a backup', async t => {
    const root = await fsp.mkdtemp(path.join(os.tmpdir(), 'porygon-manifest-'));
    t.after(() => fsp.rm(root, {recursive: true, force: true}));
    const target = path.join(root, 'manifest.json');
    await writeJsonAtomic(target, {generation: 1});
    await writeJsonAtomic(target, {generation: 2});
    assert.deepEqual(JSON.parse(await fsp.readFile(target, 'utf8')), {generation: 2});
    assert.deepEqual(JSON.parse(await fsp.readFile(`${target}.bak`, 'utf8')), {generation: 1});
    await writeJsonAtomic(target, {generation: 3});
    assert.deepEqual(JSON.parse(await fsp.readFile(target, 'utf8')), {generation: 3});
    assert.deepEqual(JSON.parse(await fsp.readFile(`${target}.bak`, 'utf8')), {generation: 2});
});

test('run lock excludes a second collector and releases cleanly', async t => {
    const root = await fsp.mkdtemp(path.join(os.tmpdir(), 'porygon-run-lock-'));
    t.after(() => fsp.rm(root, {recursive: true, force: true}));
    const lock = await acquireRunLock(root);
    await assert.rejects(
        acquireRunLock(root),
        /another counterfactual collector is already running/
    );
    await lock.release();
    const nextLock = await acquireRunLock(root);
    await nextLock.release();
});

test('choice errors are rejected and retried before accepting a decision', async () => {
    const actions = [
        {type: 'action', action: 8, action2: 14, command: '/choose switch 3, move 1 -1'},
        {type: 'action', action: 0, action2: 14, command: '/choose move 1 1, move 1 -1'},
    ];
    const sent = [];
    const writes = [];
    const agent = {
        send(message) {
            sent.push(message);
        },
        async nextMessage(type) {
            if (type === 'action') return actions.shift();
            if (type === 'episode_complete') return {steps: 1};
            throw new Error(`unexpected message request: ${type}`);
        },
    };
    const chunks = [
        '|request|{"active":[{},{}]}\n',
        '|error|[Invalid choice] Can\'t switch: The active Pokémon is trapped\n' +
            '|request|{"active":[{"trapped":true},{}]}\n',
        '|move|p1a: A|Tackle|p2a: B\n|win|Candidate\n',
    ];
    const stream = {
        async *[Symbol.asyncIterator]() {
            for (const chunk of chunks) yield chunk;
        },
        async write(command) {
            writes.push(command);
        },
    };

    const result = await drivePlayer(
        stream, agent, 'retry-test', 'Candidate', 'gen9randomdoublesbattle');
    const decisions = sent.filter(message => message.type.startsWith('decision_'));
    assert.deepEqual(decisions.map(message => message.type), [
        'decision_rejected',
        'decision_accepted',
    ]);
    assert.deepEqual(writes, [
        'switch 3, move 1 -1',
        'move 1 1, move 1 -1',
    ]);
    assert.equal(result.choiceRejections.length, 1);
    assert.equal(result.choiceRejections[0].request_id, 0);
});

test('trap disclosures require an exact public same-phase uncertainty update', () => {
    const before = {active: [{moves: [{id: 'protect'}], trapped: true},
        {moves: [{id: 'tackle'}], maybeTrapped: true}], side: {id: 'p2'}};
    const after = structuredClone(before); delete after.active[1].maybeTrapped;
    after.active[1].trapped = true; after.update = true;
    const rejection = {command: '/choose move 1, switch 6',
        message: "|error|[Unavailable choice] Can't switch: The active Pokémon is trapped"};
    const original = JSON.stringify([before, after]);
    assert.deepEqual(trapDisclosureSlots(before, rejection, after), [1]);
    assert.equal(JSON.stringify([before, after]), original);
    for (const change of [
        a => { a.update = false; },
        a => { a.active[1].moves[0].id = 'protect'; },
        a => { a.side.id = 'p1'; },
    ]) {
        const changed = structuredClone(after); change(changed);
        assert.deepEqual(trapDisclosureSlots(before, rejection, changed), []);
    }
    assert.deepEqual(trapDisclosureSlots(after, rejection, after), [], 'a known trap is not a new disclosure');
    assert.deepEqual(trapDisclosureSlots(before, {...rejection, command: '/choose switch 6, move 1'}, after), []);
    assert.deepEqual(trapDisclosureSlots(before, {...rejection, message: rejection.message.replace('Unavailable', 'Invalid')}, after), []);
});

test('drivePlayer annotates disclosed traps without changing rejection or retry handling', async () => {
    const before = {active: [{moves: [{id: 'protect'}]}, {moves: [{id: 'tackle'}], maybeTrapped: true}]};
    const after = structuredClone(before); delete after.active[1].maybeTrapped;
    after.active[1].trapped = true; after.update = true;
    const sent = [], writes = [], actions = [
        {action: 0, action2: 27, command: '/choose move 1, switch 6'},
        {action: 0, action2: 14, command: '/choose move 1, move 1 1'},
    ];
    const agent = {send(m) { sent.push(m); }, async nextMessage(type) {
        return type === 'action' ? actions.shift() : {type: 'episode_complete'};
    }};
    const stream = {async *[Symbol.asyncIterator]() {
        yield `|request|${JSON.stringify(before)}\n`;
        yield "|error|[Unavailable choice] Can't switch: The active Pokémon is trapped\n" +
            `|request|${JSON.stringify(after)}\n`;
        yield '|move|p1a: A|Protect\n|win|Candidate\n';
    }, async write(c) { writes.push(c); }};
    const r = await drivePlayer(stream, agent, 'disclosure-test', 'Candidate', 'gen9randomdoublesbattle');
    assert.deepEqual(writes, ['move 1, switch 6', 'move 1, move 1 1']);
    assert.deepEqual(sent.filter(m => m.type.startsWith('decision_')).map(m => m.type),
        ['decision_rejected', 'decision_accepted']);
    assert.equal(r.choiceRejections.length, 1);
    assert.equal(r.choiceRejections[0].classification, 'trap_disclosure');
    assert.deepEqual(r.choiceRejections[0].confirmed_trap_slots, [1]);
    const {isValid} = require('./tactical_teacher_benchmark');
    assert.equal(isValid({status: 'completed', result: {result: 'win'}, choice_rejections: r.choiceRejections}), false,
        'diagnostic annotation does not silently relax evaluation validity');
});

test('failure categories and durable JSONL retain exact messages', async t => {
    assert.equal(choiceRejectionReason("Can't switch: The active Pokémon is trapped"),
        'trapped_switch');
    assert.equal(choiceRejectionReason("Can't move: Helping Hand needs a target"),
        'missing_move_target');
    assert.equal(battleFailureReason(new Error('battle branch exceeded timeout')),
        'battle_timeout');
    assert.equal(battleFailureReason(
        new Error('counterfactual action rank is unavailable')),
        'counterfactual_rank_unavailable');
    assert.equal(battleFailureReason(new Error('showdown_client exited with 1')),
        'agent_process_error');

    const root = await fsp.mkdtemp(path.join(os.tmpdir(), 'porygon-failure-log-'));
    t.after(() => fsp.rm(root, {recursive: true, force: true}));
    const target = path.join(root, 'failures.jsonl');
    await appendJsonLineDurably(target, {
        type: 'attempt_failure', attempt: 7, reason: 'battle_error', message: 'exact error',
    });
    const record = JSON.parse((await fsp.readFile(target, 'utf8')).trim());
    assert.equal(record.attempt, 7);
    assert.equal(record.message, 'exact error');
    await appendJsonLineDurably(target, {
        type: 'choice_rejection_recovered', attempt: 8, action_rank: 0,
        role: 'candidate', player: 'A', request_id: 4, command: '/choose switch 3',
        reason: 'trapped_switch', message: "Can't switch: trapped",
    });
    const summary = await summarizeFailureLog(target);
    assert.equal(summary.logged_attempt_failures, 1);
    assert.deepEqual(summary.logged_failure_reasons, {battle_error: 1});
    assert.equal(summary.choice_rejections_recovered, 1);
    assert.deepEqual(summary.choice_rejection_reasons, {trapped_switch: 1});
});

test('resource measurements and failure logs stay bounded', () => {
    assert.equal(cpuPercentBetween(
        {idle: 500, total: 1000}, {idle: 750, total: 2000}), 75);
    const short = limitUtf8('exact error', 256);
    assert.deepEqual(short, {
        text: 'exact error', originalBytes: 11, truncated: false,
    });
    const long = limitUtf8('x'.repeat(1024), 256);
    assert.equal(long.truncated, true);
    assert.equal(long.originalBytes, 1024);
    assert.match(long.text, /\[truncated\]$/);
    assert.ok(Buffer.byteLength(long.text, 'utf8') < 300);
});

function resourceClock(cpu, memory = [20]) {
    let time = 0, cpuReads = 0, memoryReads = 0;
    const sleeps = [], logs = [];
    return {sleeps, logs, advance: milliseconds => { time += milliseconds; }, reads: () => cpuReads,
        dependencies: {now: () => time,
            readCpu: () => structuredClone(cpu[Math.min(cpuReads++, cpu.length - 1)]),
            readMemory: () => memory[Math.min(memoryReads++, memory.length - 1)],
            sleep: async milliseconds => { sleeps.push(milliseconds); time += milliseconds; },
            log: message => logs.push(message)}};
}

const RESOURCE_LIMITS = {maxSystemMemoryPercent: 65, maxSystemCpuPercent: 65,
    resourceCheckSeconds: 2, launchStaggerMilliseconds: 100};

test('frequent capacity checks retain the full cpu sampling window rather than millisecond spikes', async () => {
    const clock = resourceClock([{idle: 0, total: 0}, {idle: 1900, total: 2000},
        {idle: 3800, total: 4000}]);
    const gate = createResourceGate(RESOURCE_LIMITS, clock.dependencies);
    await gate.waitForCapacity();
    assert.deepEqual(clock.sleeps, [2000]); assert.equal(clock.reads(), 2);
    for (let index = 0; index < 1000; ++index) {
        clock.advance(1); await gate.waitForCapacity();
    }
    assert.equal(clock.reads(), 2); assert.deepEqual(clock.logs, []);
    clock.advance(1000); await gate.waitForCapacity();
    assert.equal(clock.reads(), 3); assert.deepEqual(clock.sleeps, [2000]);
});

test('sustained cpu pressure still pauses and names cpu as the cause despite low memory', async () => {
    const clock = resourceClock([{idle: 0, total: 0}, {idle: 0, total: 2000}, {idle: 1600, total: 4000}], [10]);
    await createResourceGate(RESOURCE_LIMITS, clock.dependencies).waitForCapacity();
    assert.deepEqual(clock.sleeps, [2000, 2000]);
    assert.equal(clock.logs.length, 1); assert.match(clock.logs[0], /reason=cpu memory=10\.0%\/65% cpu=100\.0%\/65%/);
});

test('a cooperative diagnostic deadline releases a resource wait without granting capacity', async () => {
    const clock = resourceClock([{idle: 0, total: 0}, {idle: 0, total: 2000}, {idle: 0, total: 4000}]);
    let active = true;
    const sleep = clock.dependencies.sleep;
    clock.dependencies.sleep = async milliseconds => { await sleep(milliseconds); active = false; };
    const bounded = createResourceGate(RESOURCE_LIMITS, clock.dependencies);
    const result = await bounded.waitForCapacity(() => active);
    assert.equal(result, false); assert.deepEqual(clock.sleeps, [2000]);
    assert.equal(await bounded.waitForCapacity(() => false), false);
});

test('memory pressure blocks immediately before cpu warmup without raising either limit', async () => {
    const clock = resourceClock([{idle: 0, total: 0}, {idle: 1900, total: 2000}], [80, 20]);
    await createResourceGate(RESOURCE_LIMITS, clock.dependencies).waitForCapacity();
    assert.deepEqual(clock.sleeps, [2000]);
    assert.match(clock.logs[0], /reason=memory memory=80\.0%\/65% cpu=warming\/65%/);
});

test('serialized launch staggering survives cached sampling and capacity checks add no launch delay', async () => {
    const clock = resourceClock([{idle: 0, total: 0}, {idle: 1900, total: 2000}]);
    const gate = createResourceGate(RESOURCE_LIMITS, clock.dependencies);
    await Promise.all([gate.waitForLaunch(), gate.waitForLaunch(), gate.waitForCapacity()]);
    assert.deepEqual(clock.sleeps, [2000, 100]); assert.deepEqual(clock.logs, []);
    const unlimited = resourceClock([{idle: 0, total: 0}]);
    await createResourceGate({...RESOURCE_LIMITS, maxSystemCpuPercent: 100}, unlimited.dependencies).waitForCapacity();
    assert.equal(unlimited.reads(), 0); assert.deepEqual(unlimited.sleeps, []);
});

test('Showdown seed tuples are deterministic and attempt-specific', () => {
    assert.equal(seedTuple(17, 4, 2), seedTuple(17, 4, 2));
    assert.notEqual(seedTuple(17, 4, 2), seedTuple(17, 5, 2));
    assert.match(seedTuple(17, 4, 2), /^\d+,\d+,\d+,\d+$/);
    assert.equal(continuationSeed(17, 4, 0), continuationSeed(17, 4, 0));
    assert.notEqual(continuationSeed(17, 4, 0), continuationSeed(17, 4, 1));
});

test('adaptive rollout allocation stops decisive pairs and extends noisy pairs', () => {
    const decisive = adaptiveRolloutDecision(
        [1, 1, 1, 1], [-1, -1, -1, -1], 4, 12, 0.9, 4);
    assert.equal(decisive.stop, true);
    assert.equal(decisive.reason, 'confidence_reached');
    assert.equal(decisive.confidence, 1);

    const uncertain = adaptiveRolloutDecision(
        [1, -1, 1, -1], [-1, 1, -1, 1], 4, 12, 0.9, 4);
    assert.equal(uncertain.stop, false);
    assert.equal(uncertain.reason, 'uncertain');

    const exhausted = adaptiveRolloutDecision(
        Array(12).fill(0), Array(12).fill(0), 4, 12, 0.9, 4);
    assert.equal(exhausted.stop, true);
    assert.equal(exhausted.reason, 'maximum_reached');
});

test('generated move semantics retain doubles-relevant roles', () => {
    const rockSlide = moveRow('rockslide');
    const protect = moveRow('protect');
    const helpingHand = moveRow('helpinghand');
    assert.deepEqual(rockSlide.slice(1, 5), [75, 90, 2, 0]);
    assert.equal(rockSlide[5], 1);
    assert.equal(rockSlide[10], 1);
    assert.equal(protect[7], 1);
    assert.equal(helpingHand[4], 5);
    assert.equal(helpingHand[19], 1);
});

test('signal audit separates action effects from same-action rollout noise', () => {
    const strongSignal = Array.from({length: 30}, (_, attempt) => ({
        attempt,
        rank0_returns: [1, 1, 1],
        rank1_returns: [-1, -1, -1],
    }));
    const signal = summarizeCounterfactualSignal(strongSignal, 3);
    assert.equal(signal.treatment_disagreement_rate, 1);
    assert.equal(signal.same_action_disagreement_rate, 0);
    assert.equal(signal.reliable_decision_rate, 1);
    assert.equal(signal.assessment.signal_above_rollout_noise, true);

    const noisy = Array.from({length: 30}, (_, attempt) => ({
        attempt,
        rank0_returns: [1, -1, 1],
        rank1_returns: [-1, 1, -1],
    }));
    const noise = summarizeCounterfactualSignal(noisy, 3);
    assert.equal(noise.estimated_action_effect_variance, 0);
    assert.equal(noise.reliable_decision_rate, 0);
    assert.equal(noise.assessment.signal_above_rollout_noise, false);

    const smallConsistentLift = Array.from({length: 100}, (_, attempt) => ({
        attempt,
        rank0_returns: [1, 1, 1],
        rank1_returns: attempt < 4 ? [-1, -1, -1] : [1, 1, 1],
    }));
    const confidenceBased = summarizeCounterfactualSignal(smallConsistentLift, 3);
    assert.ok(confidenceBased.disagreement_rate_lift < 0.05);
    assert.ok(confidenceBased.paired_disagreement_lift_lower_95 > 0);
    assert.equal(
        confidenceBased.assessment.treatment_exceeds_same_action_noise, true);
});
