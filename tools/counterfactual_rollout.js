#!/usr/bin/env node

'use strict';

const fs = require('fs');
const fsp = fs.promises;
const os = require('os');
const path = require('path');
const readline = require('readline');
const {spawn} = require('child_process');
const {performance} = require('node:perf_hooks');

const REPO_ROOT = path.resolve(__dirname, '..');
const CLIENT_EXE = path.join(REPO_ROOT, 'build-fresh', 'showdown_client.exe');
const SHOWDOWN_DIR = path.join(REPO_ROOT, 'external', 'pokemon-showdown');

function parseToml(text) {
    const values = {};
    for (const rawLine of text.split(/\r?\n/)) {
        const line = rawLine.replace(/\s+#.*$/, '').trim();
        if (!line || line.startsWith('[')) continue;
        const match = line.match(/^([A-Za-z0-9_]+)\s*=\s*(.+)$/);
        if (!match) continue;
        let value = match[2].trim();
        if (value.startsWith('"') && value.endsWith('"')) {
            value = value.slice(1, -1);
        } else if (value === 'true' || value === 'false') {
            value = value === 'true';
        } else if (/^-?\d+$/.test(value)) {
            value = Number.parseInt(value, 10);
        }
        values[match[1].replaceAll('_', '-')] = value;
    }
    return values;
}

function parseArgs(argv) {
    const cli = {};
    for (let i = 0; i < argv.length; ++i) {
        const token = argv[i];
        if (!token.startsWith('--')) throw new Error(`unexpected argument: ${token}`);
        const key = token.slice(2);
        if (i + 1 >= argv.length || argv[i + 1].startsWith('--')) {
            cli[key] = true;
        } else {
            cli[key] = argv[++i];
        }
    }
    const configPath = path.resolve(REPO_ROOT, cli.config || 'config/experimental/counterfactual_rollout.toml');
    let config = {};
    if (fs.existsSync(configPath)) config = parseToml(fs.readFileSync(configPath, 'utf8'));
    return {...config, ...cli, config: configPath};
}

function integerOption(options, name, fallback, minimum = Number.MIN_SAFE_INTEGER) {
    const value = options[name] === undefined ? fallback : Number.parseInt(String(options[name]), 10);
    if (!Number.isSafeInteger(value) || value < minimum) {
        throw new Error(`--${name} must be an integer >= ${minimum}`);
    }
    return value;
}

function numberOption(options, name, fallback, minimum, maximum) {
    const value = options[name] === undefined ? fallback : Number(options[name]);
    if (!Number.isFinite(value) || value < minimum || value > maximum) {
        throw new Error(`--${name} must be between ${minimum} and ${maximum}`);
    }
    return value;
}

function booleanOption(options, name, fallback) {
    if (options[name] === undefined) return fallback;
    const value = String(options[name]).toLowerCase();
    if (value === 'true' || value === '1') return true;
    if (value === 'false' || value === '0') return false;
    throw new Error(`--${name} must be true or false`);
}

function resolveOptions(argv) {
    const options = parseArgs(argv);
    const runName = String(options['run-name'] || '').trim();
    const checkpoint = path.resolve(REPO_ROOT, String(options.checkpoint || ''));
    const opponentCheckpoint = path.resolve(
        REPO_ROOT, String(options['opponent-checkpoint'] || options.checkpoint || '')
    );
    const decisionMin = integerOption(options, 'decision-min', 0, 0);
    const decisionMax = integerOption(options, 'decision-max', 7, decisionMin);
    const branchConcurrency = integerOption(options, 'branch-concurrency', 3, 1);
    const concurrency = integerOption(options, 'concurrency', 1, 1);
    const maxAgentProcesses = integerOption(options, 'max-agent-processes', 8, 2);
    const maxSystemMemoryPercent = integerOption(
        options, 'max-system-memory-percent', 70, 1);
    const maxSystemCpuPercent = integerOption(
        options, 'max-system-cpu-percent', 75, 1);
    const legacyRepeats = options['repeats-per-action'] === undefined
        ? null : integerOption(options, 'repeats-per-action', 4, 2);
    const minRepeatsPerAction = legacyRepeats ?? integerOption(
        options, 'min-repeats-per-action', 4, 2);
    const maxRepeatsPerAction = legacyRepeats ?? integerOption(
        options, 'max-repeats-per-action', 12, minRepeatsPerAction);
    const adaptiveRepeatStep = integerOption(
        options, 'adaptive-repeat-step', 4, 1);
    if (!runName) throw new Error('--run-name is required');
    if (!options.checkpoint) throw new Error('--checkpoint is required');
    if (!fs.existsSync(checkpoint)) throw new Error(`checkpoint not found: ${checkpoint}`);
    if (!fs.existsSync(opponentCheckpoint)) {
        throw new Error(`opponent checkpoint not found: ${opponentCheckpoint}`);
    }
    if (!fs.existsSync(CLIENT_EXE)) throw new Error(`trainer executable not found: ${CLIENT_EXE}`);
    if (!fs.existsSync(path.join(SHOWDOWN_DIR, 'dist', 'sim', 'index.js'))) {
        throw new Error(`built Showdown simulator not found: ${SHOWDOWN_DIR}`);
    }
    if (concurrency * branchConcurrency * 2 > maxAgentProcesses) {
        throw new Error(
            `requested concurrency can launch ${concurrency * branchConcurrency * 2} ` +
            `agent processes, above --max-agent-processes ${maxAgentProcesses}`
        );
    }
    if (maxSystemMemoryPercent > 100 || maxSystemCpuPercent > 100) {
        throw new Error('system resource percentage limits must be between 1 and 100');
    }
    const format = String(options.format || 'gen9randomdoublesbattle');
    if (!format.toLowerCase().includes('double') && !format.toLowerCase().includes('vgc')) {
        throw new Error('counterfactual rollout currently supports doubles formats only');
    }
    return {
        runName,
        checkpoint,
        opponentCheckpoint,
        format,
        pairs: integerOption(options, 'pairs', 500, 1),
        minRepeatsPerAction,
        maxRepeatsPerAction,
        adaptiveRepeatStep,
        adaptiveConfidence: numberOption(
            options, 'adaptive-confidence', 0.90, 0.5, 1.0),
        requiredActionSemanticDim: integerOption(
            options, 'required-action-semantic-dim', 244, 1),
        branchConcurrency,
        concurrency,
        maxAgentProcesses,
        agentOmpThreads: integerOption(options, 'agent-omp-threads', 1, 1),
        maxSystemMemoryPercent,
        maxSystemCpuPercent,
        resourceCheckSeconds: integerOption(
            options, 'resource-check-seconds', 2, 1),
        launchStaggerMilliseconds: integerOption(
            options, 'launch-stagger-ms', 500, 0),
        failureMessageLimitBytes: integerOption(
            options, 'failure-message-limit-bytes', 16384, 256),
        decisionMin,
        decisionMax,
        seed: integerOption(options, 'seed', 20260911, 0),
        battleTimeoutSeconds: integerOption(options, 'battle-timeout-seconds', 180, 1),
        maxAttemptMultiplier: integerOption(options, 'max-attempt-multiplier', 3, 1),
        manifestCheckpointResults: integerOption(
            options, 'manifest-checkpoint-results', 10, 1),
        resume: booleanOption(options, 'resume', true),
        configPath: options.config,
    };
}

function mix32(value) {
    let x = value >>> 0;
    x ^= x >>> 16;
    x = Math.imul(x, 0x7feb352d);
    x ^= x >>> 15;
    x = Math.imul(x, 0x846ca68b);
    x ^= x >>> 16;
    return x >>> 0;
}

function seedTuple(base, attempt, lane) {
    const values = [];
    for (let i = 0; i < 4; ++i) {
        values.push(mix32(base + Math.imul(attempt + 1, 0x9e3779b9) + lane * 17 + i) & 0xffff);
    }
    return values.join(',');
}

function inferenceSeed(base, attempt, lane) {
    return mix32(base + Math.imul(attempt + 1, 0x85ebca6b) + lane * 101) & 0x7fffffff;
}

function continuationSeed(base, attempt, repeat) {
    return seedTuple(base, attempt, repeat + 16);
}

class AgentProcess {
    constructor(checkpoint, inferenceSeedValue, intervention, ompThreads, tacticalTeacher = false, onSend = null, inferencePolicy = 'sample', tacticalAudit = false, tacticalTargets = false, targetOptions = {}) {
        if (targetOptions.decoder !== undefined && (!['sample', 'argmax'].includes(targetOptions.decoder) ||
                (targetOptions.decoder === 'argmax' && (!targetOptions.sidecar || !targetOptions.contextual))))
            throw new Error('target argmax requires a contextual sidecar');
        if (targetOptions.audit && (!targetOptions.contextual || targetOptions.decoder !== 'argmax'))
            throw new Error('passive target audit requires contextual argmax inference');
        if (targetOptions.labels && (tacticalTeacher || intervention || tacticalAudit || tacticalTargets || inferencePolicy !== 'sample'))
            throw new Error('target labels require unchanged sampled play');
        if (targetOptions.sidecar && (targetOptions.labels || tacticalTeacher || intervention || tacticalAudit || tacticalTargets || inferencePolicy !== 'sample'))
            throw new Error('learned targets exclude teacher labels and inference overrides');
        if (targetOptions.slotLocal && (!targetOptions.sidecar || !targetOptions.contextual))
            throw new Error('slot-local targeting requires contextual evaluation');
        this.targetOptions = targetOptions;
        if (!['sample', 'greedy'].includes(inferencePolicy) || (inferencePolicy === 'greedy' && (tacticalTeacher || intervention)))
            throw new Error('greedy inference is evaluation-only and excludes tactical/counterfactual overrides');
        if (tacticalAudit && (tacticalTeacher || intervention))
            throw new Error('passive tactical audit excludes teacher/counterfactual overrides');
        if (tacticalTargets && (tacticalTeacher || intervention || tacticalAudit || inferencePolicy !== 'sample'))
            throw new Error('target-only intervention requires plain sampled inference');
        this.checkpoint = checkpoint;
        this.inferenceSeed = inferenceSeedValue;
        this.intervention = intervention;
        this.ompThreads = ompThreads;
        this.tacticalTeacher = tacticalTeacher;
        this.onSend = onSend;
        this.inferencePolicy = inferencePolicy;
        this.tacticalAudit = tacticalAudit;
        this.tacticalTargets = tacticalTargets;
        this.process = null;
        this.messages = [];
        this.waiters = [];
        this.stderr = [];
        this.exitError = null;
    }

    async start() {
        const args = [
            '--battle-agent', this.checkpoint,
            '--inference-seed', String(this.inferenceSeed),
            '--reward-mode', 'terminal',
        ];
        if (this.tacticalTeacher) args.push('--tactical-teacher', '1');
        if (this.inferencePolicy === 'greedy') args.push('--inference-policy', 'greedy');
        if (this.tacticalAudit) args.push('--tactical-audit', '1');
        if (this.tacticalTargets) args.push('--tactical-targets', '1');
        if (this.targetOptions.labels) args.push('--target-labels', '1');
        if (this.targetOptions.sidecar) args.push('--target-sidecar', this.targetOptions.sidecar);
        if (this.targetOptions.decoder === 'argmax') args.push('--target-decoder', 'argmax');
        if (this.targetOptions.audit) args.push('--target-audit', '1');
        if (this.targetOptions.slotLocal) args.push('--target-slot-local', '1');
        if (this.intervention) {
            args.push(
                '--counterfactual-decision', String(this.intervention.decisionIndex),
                '--counterfactual-rank', String(this.intervention.actionRank)
            );
        }
        this.process = await this.launch(args);
        const stdout = readline.createInterface({input: this.process.stdout});
        const stderr = readline.createInterface({input: this.process.stderr});
        stdout.on('line', line => {
            try {
                this.pushMessage(JSON.parse(line));
            } catch (_) {
                this.stderr.push(`stdout: ${line}`);
            }
        });
        stderr.on('line', line => {
            this.stderr.push(line);
            if (this.stderr.length > 20) this.stderr.shift();
        });
        this.process.once('exit', code => {
            if (code !== 0 || this.waiters.length > 0) {
                this.exitError = new Error(
                    `showdown_client exited with ${code}: ${this.stderr.join(' | ')}`
                );
                for (const waiter of this.waiters.splice(0)) waiter.reject(this.exitError);
            }
        });
        const ready = await this.nextMessage('ready');
        if (this.targetOptions.sidecar && (ready.capabilities?.target_sidecar !== true || ready.capabilities?.training !== false))
            throw new Error('runtime does not advertise evaluation-only learned targets; rebuild the client');
        if (this.targetOptions.sidecar && (ready.capabilities?.target_context_version === 1) !== !!this.targetOptions.contextual)
            throw new Error('loaded target sidecar format differs from the configured context mode');
        if (this.targetOptions.sidecar && (ready.capabilities?.target_decoder || 'sample') !== (this.targetOptions.decoder || 'sample'))
            throw new Error('runtime target decoder differs from the configured evaluation mode');
        if (this.targetOptions.audit && ready.capabilities?.target_audit !== true)
            throw new Error('runtime does not advertise passive target auditing');
        if (!!ready.capabilities?.target_slot_local !== !!this.targetOptions.slotLocal)
            throw new Error('runtime target eligibility differs from the configured evaluation mode');
        if (this.targetOptions.labels && (ready.capabilities?.target_labels !== true || ready.capabilities?.training !== false))
            throw new Error('runtime does not advertise passive target labels; rebuild the client');
        if (this.targetOptions.contextVersion === 1 && ready.capabilities?.target_context_version !== 1)
            throw new Error('runtime does not advertise visible target context; rebuild the client');
        if (this.tacticalTargets && (ready.capabilities?.tactical_targets !== true || ready.capabilities?.training !== false))
            throw new Error('runtime does not advertise evaluation-only target intervention; rebuild the client');
        if (this.tacticalAudit && (ready.capabilities?.tactical_audit !== true || ready.capabilities?.training !== false))
            throw new Error('runtime does not advertise passive tactical auditing; rebuild the client');
        if (this.inferencePolicy === 'greedy' && (ready.capabilities?.inference_policy !== 'greedy' ||
                ready.capabilities?.training !== false))
            throw new Error('runtime does not advertise evaluation-only greedy decoding; rebuild the client');
        if (this.tacticalTeacher && (ready.capabilities?.tactical_teacher !== true ||
                ready.capabilities?.training !== false)) {
            throw new Error('runtime does not advertise evaluation-only tactical teacher support; rebuild the client');
        }
    }

    launch(args) {
        return spawn(CLIENT_EXE, args, {
            cwd: REPO_ROOT,
            env: {...process.env, PORYGON_OMP_THREADS: String(this.ompThreads)},
            windowsHide: true,
            stdio: ['pipe', 'pipe', 'pipe'],
        });
    }

    pushMessage(message) {
        if (message.type === 'error') {
            const error = new Error(`showdown_client: ${message.message || 'runtime error'}`);
            for (const waiter of this.waiters.splice(0)) waiter.reject(error);
            this.exitError = error;
            return;
        }
        const waiterIndex = this.waiters.findIndex(waiter => waiter.type === message.type);
        if (waiterIndex >= 0) {
            const [waiter] = this.waiters.splice(waiterIndex, 1);
            waiter.resolve(message);
        } else {
            this.messages.push(message);
        }
    }

    nextMessage(type) {
        if (this.exitError) return Promise.reject(this.exitError);
        const index = this.messages.findIndex(message => message.type === type);
        if (index >= 0) return Promise.resolve(this.messages.splice(index, 1)[0]);
        return new Promise((resolve, reject) => this.waiters.push({type, resolve, reject}));
    }

    send(payload) {
        if (!this.process || !this.process.stdin.writable) {
            throw new Error('attempted to write to a closed showdown_client');
        }
        const line = `${JSON.stringify(payload)}\n`;
        if (this.onSend) this.onSend(line);
        this.process.stdin.write(line);
    }

    async close() {
        if (!this.process) return;
        const process = this.process;
        this.process = null;
        if (process.stdin.writable) process.stdin.end();
        if (process.exitCode === null) {
            await new Promise(resolve => process.once('exit', resolve));
        }
    }

    terminate() {
        if (this.process && this.process.exitCode === null) this.process.kill();
    }
}

function runtimeEvent(battleId, sequence, line) {
    return {type: 'event', battle_id: battleId, seq: sequence, line};
}

function terminalResult(line, playerName) {
    if (line.startsWith('|tie|')) return {result: 'draw', reward: 0};
    if (!line.startsWith('|win|')) return null;
    const winner = line.slice('|win|'.length);
    return winner === playerName ? {result: 'win', reward: 1} : {result: 'loss', reward: -1};
}

async function drivePlayer(stream, agent, battleId, playerName, format, beforeChoice = null) {
    let sequence = 0;
    let episode = null;
    let intervention = null;
    let pendingDecision = null;
    let result = null;
    const choiceRejections = [];
    let lastRequest = null;
    let rejectedChoice = null;
    agent.send({
        type: 'battle_start',
        battle_id: battleId,
        format,
        is_doubles: true,
    });
    for await (const chunk of stream) {
        for (const line of chunk.split('\n')) {
            if (!line) continue;
            if (line.startsWith('|error|')) {
                if (!pendingDecision) {
                    throw new Error(`Showdown reported an unexpected choice error: ${line}`);
                }
                agent.send({
                    ...pendingDecision,
                    type: 'decision_rejected',
                    reason: line,
                });
                const rejection = {
                    player: playerName,
                    request_id: pendingDecision.request_id,
                    command: pendingDecision.command,
                    message: line,
                };
                choiceRejections.push(rejection);
                rejectedChoice = {request: lastRequest, rejection};
                pendingDecision = null;
                ++sequence;
                continue;
            }
            if (pendingDecision) {
                agent.send(pendingDecision);
                pendingDecision = null;
            }
            if (line.startsWith('|request|')) {
                const request = JSON.parse(line.slice('|request|'.length));
                if (request) await agent.observeRequest?.(request);
                if (!request || request.wait) continue;
                if (rejectedChoice) {
                    annotateChoiceDisclosure(rejectedChoice.request, rejectedChoice.rejection, request);
                    rejectedChoice = null;
                }
                lastRequest = request;
                agent.send({
                    type: 'request',
                    battle_id: battleId,
                    request_id: sequence,
                    payload: request,
                });
                let action;
                try {
                    action = await agent.nextMessage('action');
                } catch (error) {
                    error.message = `${error.message}; battle_id=${battleId}; request=${JSON.stringify(request)}`;
                    throw error;
                }
                if (action.counterfactual) intervention = action;
                if (beforeChoice) await beforeChoice(action);
                pendingDecision = {
                    type: 'decision_accepted',
                    battle_id: battleId,
                    request_id: sequence,
                    action: action.action,
                    action2: action.action2,
                    command: action.command,
                };
                const command = String(action.command).replace(/^\/choose\s+/, '');
                await stream.write(command);
            } else {
                const terminal = terminalResult(line, playerName);
                if (terminal && !result) {
                    result = terminal;
                    agent.send({type: 'terminal', battle_id: battleId, ...terminal});
                    agent.send({type: 'battle_end', battle_id: battleId});
                    episode = await agent.nextMessage('episode_complete');
                } else if (!terminal) {
                    agent.send(runtimeEvent(battleId, sequence, line));
                }
            }
            ++sequence;
        }
    }
    if (!episode || !result) throw new Error(`battle ${battleId} ended without an episode`);
    return {episode, intervention, result, choiceRejections};
}

async function runBranch(
    sim, options, resourceGate, attempt, decisionIndex, actionRank, repeat
) {
    const battleId = `counterfactual-${attempt}-${actionRank}-${repeat}`;
    const candidateName = 'CounterfactualCandidate';
    const opponentName = 'CounterfactualOpponent';
    const battle = new sim.BattleStream();
    const streams = sim.getPlayerStreams(battle);
    const candidate = new AgentProcess(
        options.checkpoint,
        inferenceSeed(options.seed, attempt, 0),
        {decisionIndex, actionRank},
        options.agentOmpThreads
    );
    const opponent = new AgentProcess(
        options.opponentCheckpoint,
        inferenceSeed(options.seed, attempt, 1),
        null,
        options.agentOmpThreads
    );
    let timeout;
    try {
        await resourceGate.waitForLaunch();
        const work = (async () => {
            await Promise.all([candidate.start(), opponent.start()]);
            const candidateDrive = drivePlayer(
                streams.p1, candidate, battleId, candidateName, options.format,
                async action => {
                    if (action.counterfactual) {
                        await streams.omniscient.write(
                            `>reseed ${continuationSeed(options.seed, attempt, repeat)}`);
                    }
                });
            const opponentDrive = drivePlayer(
                streams.p2, opponent, battleId, opponentName, options.format);
            const drain = (async () => {
                for await (const _chunk of streams.omniscient) {
                    // draining the simulator output buffer
                }
            })();
            const spec = {formatid: options.format, seed: seedTuple(options.seed, attempt, 0)};
            const p1 = {name: candidateName, seed: seedTuple(options.seed, attempt, 1)};
            const p2 = {name: opponentName, seed: seedTuple(options.seed, attempt, 2)};
            await streams.omniscient.write(
                `>start ${JSON.stringify(spec)}\n` +
                `>player p1 ${JSON.stringify(p1)}\n` +
                `>player p2 ${JSON.stringify(p2)}`
            );
            const [candidateResult, opponentResult] = await Promise.all([
                candidateDrive, opponentDrive, drain,
            ]);
            candidateResult.choiceRejections = [
                ...candidateResult.choiceRejections.map(rejection => ({
                    ...rejection,
                    role: 'candidate',
                    action_rank: actionRank,
                    repeat,
                })),
                ...opponentResult.choiceRejections.map(rejection => ({
                    ...rejection,
                    role: 'opponent',
                    action_rank: actionRank,
                    repeat,
                })),
            ];
            return candidateResult;
        })();
        const timedOut = new Promise((_, reject) => {
            timeout = setTimeout(() => {
                candidate.terminate();
                opponent.terminate();
                reject(new Error(
                    `battle branch exceeded ${options.battleTimeoutSeconds}s timeout`));
            }, options.battleTimeoutSeconds * 1000);
        });
        return await Promise.race([work, timedOut]);
    } finally {
        clearTimeout(timeout);
        try {
            await streams.omniscient.writeEnd();
        } catch (_) {
            // input already closed after a completed battle stream
        }
        await Promise.all([candidate.close(), opponent.close()]);
    }
}

function equalPrefix(left, right, count) {
    if (!Array.isArray(left) || !Array.isArray(right) || left.length < count || right.length < count) {
        return false;
    }
    for (let i = 0; i < count; ++i) {
        if (left[i] !== right[i]) return false;
    }
    return true;
}

function interventionChoice(action) {
    return {
        action: action.action,
        action2: action.action2,
        slot0_target: action.slot0_target_index,
        slot1_target: action.slot1_target_index,
    };
}

function choicesDiffer(left, right) {
    return left.action !== right.action || left.action2 !== right.action2 ||
        left.slot0_target !== right.slot0_target || left.slot1_target !== right.slot1_target;
}

function buildCounterfactualSample(action, pairId, policyTag, returnValue, rollout = null) {
    const sample = {
        type: 'counterfactual_sample',
        pair_id: pairId,
        policy_tag: policyTag,
        action_rank: action.counterfactual.action_rank,
        decision_index: action.counterfactual.decision_index,
        action: action.action,
        action2: action.action2,
        slot0_has_action: action.slot0_has_action,
        slot0_kind: action.slot0_kind,
        slot0_move_index: action.slot0_move_index,
        slot0_switch_index: action.slot0_switch_index,
        slot0_use_tera: action.slot0_use_tera,
        slot0_target_index: action.slot0_target_index,
        slot0_target_mask: action.slot0_target_mask,
        slot1_has_action: action.slot1_has_action,
        slot1_kind: action.slot1_kind,
        slot1_move_index: action.slot1_move_index,
        slot1_switch_index: action.slot1_switch_index,
        slot1_use_tera: action.slot1_use_tera,
        slot1_target_index: action.slot1_target_index,
        slot1_target_mask: action.slot1_target_mask,
        baseline_value: action.baseline_value,
        behavior_log_prob: action.behavior_log_prob,
        target_value: returnValue,
        hidden_dim: action.hidden_dim,
        hidden_state: action.hidden_state,
        legal_mask: action.legal_mask,
    };
    if (Array.isArray(action.action_semantics)) {
        sample.action_semantics = action.action_semantics;
    }
    if (rollout) {
        sample.rollout_returns = rollout.returns;
        sample.rollout_count = rollout.returns.length;
        sample.rollout_variance = rollout.variance;
        sample.continuation_seeds = rollout.continuationSeeds;
        sample.rollout_stop_reason = rollout.stopReason;
        sample.paired_preference_confidence = rollout.preferenceConfidence;
    }
    return sample;
}

function mean(values) {
    return values.reduce((total, value) => total + value, 0) / values.length;
}

function sampleVariance(values, average = mean(values)) {
    if (values.length < 2) return 0;
    return values.reduce((total, value) => total + (value - average) ** 2, 0) /
        (values.length - 1);
}

function normalTwoSidedConfidence(zScore) {
    if (!Number.isFinite(zScore) || zScore < 0) return 0;
    const p = 0.3275911;
    const a1 = 0.254829592;
    const a2 = -0.284496736;
    const a3 = 1.421413741;
    const a4 = -1.453152027;
    const a5 = 1.061405429;
    const x = zScore / Math.sqrt(2);
    const t = 1 / (1 + p * x);
    const polynomial = (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t;
    return Math.max(0, Math.min(1, 1 - polynomial * Math.exp(-x * x)));
}

function adaptiveRolloutDecision(
    rank0Returns,
    rank1Returns,
    minRepeats,
    maxRepeats,
    requiredConfidence,
    repeatStep = 1
) {
    const count = Math.min(rank0Returns.length, rank1Returns.length);
    if (count < minRepeats) {
        return {stop: false, confidence: 0, reason: 'minimum_not_reached'};
    }
    const differences = [];
    for (let i = 0; i < count; ++i) {
        differences.push(rank0Returns[i] - rank1Returns[i]);
    }
    const average = mean(differences);
    const variance = sampleVariance(differences, average);
    const plannedLooks = Math.ceil((maxRepeats - minRepeats) / repeatStep) + 1;
    const perLookConfidence = 1 - (1 - requiredConfidence) / plannedLooks;
    let confidence = 0;
    if (Math.abs(average) > Number.EPSILON) {
        confidence = variance <= Number.EPSILON
            ? 1
            : normalTwoSidedConfidence(
                Math.abs(average) / Math.sqrt(variance / count));
    }
    if (confidence >= perLookConfidence) {
        return {
            stop: true, confidence, perLookConfidence,
            reason: 'confidence_reached',
        };
    }
    if (count >= maxRepeats) {
        return {
            stop: true, confidence, perLookConfidence,
            reason: 'maximum_reached',
        };
    }
    return {stop: false, confidence, perLookConfidence, reason: 'uncertain'};
}

async function runBranchRequests(
    sim, options, resourceGate, attempt, decisionIndex, requests
) {
    const completed = new Array(requests.length);
    let nextRequest = 0;
    async function worker() {
        while (nextRequest < requests.length) {
            const index = nextRequest++;
            const request = requests[index];
            completed[index] = await runBranch(
                sim, options, resourceGate, attempt, decisionIndex,
                request.rank, request.repeat);
        }
    }
    await Promise.all(Array.from(
        {length: Math.min(options.branchConcurrency, requests.length)},
        () => worker()));
    return completed;
}

async function collectReplicatedBranches(
    sim, options, resourceGate, attempt, decisionIndex
) {
    const initialRequests = [];
    for (let repeat = 0; repeat < options.minRepeatsPerAction; ++repeat) {
        for (let rank = 0; rank < 2; ++rank) {
            initialRequests.push({rank, repeat});
        }
    }
    const initial = await runBranchRequests(
        sim, options, resourceGate, attempt, decisionIndex, initialRequests);
    const rank0 = initial.filter((_, index) => index % 2 === 0);
    const rank1 = initial.filter((_, index) => index % 2 === 1);
    let decision;
    while (true) {
        decision = adaptiveRolloutDecision(
            rank0.map(branch => branch.result.reward),
            rank1.map(branch => branch.result.reward),
            options.minRepeatsPerAction,
            options.maxRepeatsPerAction,
            options.adaptiveConfidence,
            options.adaptiveRepeatStep);
        if (decision.stop) break;
        const nextRepeatCount = Math.min(
            options.maxRepeatsPerAction,
            rank0.length + options.adaptiveRepeatStep);
        const requests = [];
        for (let repeat = rank0.length; repeat < nextRepeatCount; ++repeat) {
            requests.push({rank: 0, repeat}, {rank: 1, repeat});
        }
        const next = await runBranchRequests(
            sim, options, resourceGate, attempt, decisionIndex,
            requests);
        for (let index = 0; index < next.length; index += 2) {
            rank0.push(next[index]);
            rank1.push(next[index + 1]);
        }
    }
    return {rank0, rank1, adaptive: decision};
}

async function runPair(sim, options, resourceGate, attempt) {
    const decisionSpan = options.decisionMax - options.decisionMin + 1;
    const decisionIndex = options.decisionMin + (attempt % decisionSpan);
    const branches = await collectReplicatedBranches(
        sim, options, resourceGate, attempt, decisionIndex);
    const allBranches = [...branches.rank0, ...branches.rank1];
    const choiceRejections = allBranches.flatMap(branch => branch.choiceRejections);
    if (allBranches.some(branch => !branch.intervention)) {
        return {
            valid: false,
            reason: 'intervention_not_reached',
            message: 'one or more branches ended before reaching the requested intervention',
            choiceRejections,
        };
    }
    const reference = branches.rank0[0].intervention;
    if (allBranches.some(branch =>
        branch.intervention.hidden_dim !== reference.hidden_dim ||
        !equalPrefix(
            branch.intervention.hidden_state, reference.hidden_state,
            reference.hidden_dim) ||
        !equalPrefix(branch.intervention.legal_mask, reference.legal_mask, 28))) {
        return {
            valid: false,
            reason: 'pre_intervention_state_mismatch',
            message: 'repeated branches did not expose the same pre-intervention state',
            choiceRejections,
        };
    }
    if (allBranches.some(branch =>
            !Array.isArray(branch.intervention.action_semantics) ||
            branch.intervention.action_semantics.length !==
                options.requiredActionSemanticDim)) {
        return {
            valid: false,
            reason: 'action_semantic_schema_mismatch',
            message: `runtime did not emit ${options.requiredActionSemanticDim} action semantics`,
            choiceRejections,
        };
    }
    const choice0 = interventionChoice(branches.rank0[0].intervention);
    const choice1 = interventionChoice(branches.rank1[0].intervention);
    if (branches.rank0.some(branch =>
            choicesDiffer(choice0, interventionChoice(branch.intervention))) ||
            branches.rank1.some(branch =>
                choicesDiffer(choice1, interventionChoice(branch.intervention)))) {
        return {
            valid: false,
            reason: 'repeated_action_mismatch',
            message: 'an action rank resolved differently across continuation repeats',
            choiceRejections,
        };
    }
    if (!choicesDiffer(choice0, choice1)) {
        return {
            valid: false,
            reason: 'ranked_actions_not_distinct',
            message: 'rank zero and rank one resolved to the same action and targets',
            choiceRejections,
        };
    }
    const pairId = `counterfactual-pair-${attempt}`;
    const rank0Returns = branches.rank0.map(branch => branch.result.reward);
    const rank1Returns = branches.rank1.map(branch => branch.result.reward);
    const rank0Mean = mean(rank0Returns);
    const rank1Mean = mean(rank1Returns);
    const continuationSeeds = Array.from(
        {length: rank0Returns.length},
        (_, repeat) => continuationSeed(options.seed, attempt, repeat));
    const rank0Rollout = {
        returns: rank0Returns,
        variance: sampleVariance(rank0Returns, rank0Mean),
        continuationSeeds,
        stopReason: branches.adaptive.reason,
        preferenceConfidence: branches.adaptive.confidence,
    };
    const rank1Rollout = {
        returns: rank1Returns,
        variance: sampleVariance(rank1Returns, rank1Mean),
        continuationSeeds,
        stopReason: branches.adaptive.reason,
        preferenceConfidence: branches.adaptive.confidence,
    };
    return {
        valid: true,
        pairId,
        attempt,
        decisionIndex,
        rank0Return: rank0Mean,
        rank1Return: rank1Mean,
        rank0Returns,
        rank1Returns,
        choice0,
        choice1,
        adaptiveConfidence: branches.adaptive.confidence,
        adaptiveStopReason: branches.adaptive.reason,
        choiceRejections,
        records: [
            buildCounterfactualSample(
                branches.rank0[0].intervention, pairId, options.checkpoint,
                rank0Mean, rank0Rollout),
            buildCounterfactualSample(
                branches.rank1[0].intervention, pairId, options.checkpoint,
                rank1Mean, rank1Rollout),
        ],
    };
}

async function syncFile(filePath) {
    const handle = await fsp.open(filePath, 'r+');
    try {
        await handle.sync();
    } finally {
        await handle.close();
    }
}

async function writeTextAtomic(filePath, content, keepBackup = false) {
    const temporary = `${filePath}.tmp`;
    const handle = await fsp.open(temporary, 'w');
    try {
        await handle.writeFile(content, 'utf8');
        await handle.sync();
    } finally {
        await handle.close();
    }

    if (keepBackup && fs.existsSync(filePath)) {
        const backup = `${filePath}.bak`;
        const backupTemporary = `${backup}.tmp`;
        await fsp.copyFile(filePath, backupTemporary);
        await syncFile(backupTemporary);
        await fsp.rename(backupTemporary, backup);
    }
    await fsp.rename(temporary, filePath);
}

async function writeJsonAtomic(filePath, value) {
    await writeTextAtomic(filePath, `${JSON.stringify(value, null, 2)}\n`, true);
}

async function appendJsonLineDurably(filePath, value) {
    const handle = await fsp.open(filePath, 'a');
    try {
        await handle.writeFile(`${JSON.stringify(value)}\n`, 'utf8');
        await handle.sync();
    } finally {
        await handle.close();
    }
}

function choiceRejectionReason(message) {
    const normalized = String(message || '').toLowerCase();
    if (normalized.includes("can't switch") && normalized.includes('trapped')) {
        return 'trapped_switch';
    }
    if (normalized.includes('needs a target')) return 'missing_move_target';
    if (normalized.includes('invalid target')) return 'invalid_move_target';
    return 'other_choice_rejection';
}

function trapDisclosureSlots(previous, rejection, updated) {
    // some traps hidden until a switch attempt
    // public same phase update without inferring an opposing ability
    if (!rejection.message?.startsWith('|error|[Unavailable choice]') ||
            choiceRejectionReason(rejection.message) !== 'trapped_switch' || updated?.update !== true ||
            !Array.isArray(previous?.active) || !Array.isArray(updated.active) ||
            previous.active.length !== updated.active.length) return [];
    const choices = String(rejection.command).replace(/^\/choose\s+/, '').split(',');
    if (choices.length !== previous.active.length) return [];
    const before = structuredClone(previous), after = structuredClone(updated), slots = [];
    delete before.update; delete after.update;
    for (let slot = 0; slot < choices.length; ++slot) {
        const a = before.active[slot], b = after.active[slot];
        if (/^\s*switch\s+[1-6]\s*$/.test(choices[slot]) && a?.maybeTrapped === true &&
                a.trapped !== true && b?.trapped === true && !b.maybeTrapped) {
            slots.push(slot);
            delete a.maybeTrapped; delete a.trapped;
            delete b.maybeTrapped; delete b.trapped;
        }
    }
    return slots.length && require('node:util').isDeepStrictEqual(before, after) ? slots : [];
}

function choiceDisclosure(previous, rejection, updated) {
    // only player requests compared without consulting simulator state
    if (!previous || !updated || JSON.stringify([previous, updated]).length > 65536) return null;
    const message = String(rejection.message || '').replace(/^\|error\|/, '');
    const normalized = {...rejection, message: `|error|${message}`};
    const trapped = trapDisclosureSlots(previous, normalized, updated);
    if (trapped.length) return {classification: 'trap_disclosure', confirmed_trap_slots: trapped};
    const match = /^\[Unavailable choice\] Can't move: (.+)'s (.+) is disabled$/.exec(message);
    if (!match || updated.update !== true || previous.forceSwitch || updated.forceSwitch ||
            !Array.isArray(previous.active) || !Array.isArray(updated.active) ||
            previous.active.length !== updated.active.length || previous.active.length > 2) return null;
    const choices = String(rejection.command).replace(/^\/choose\s+/, '').split(',').map(c => c.trim());
    if (choices.length !== previous.active.length) return null;
    const before = structuredClone(previous), after = structuredClone(updated), slots = [];
    delete before.update; delete after.update;
    for (let slot = 0; slot < choices.length; ++slot) {
        const choice = /^move\s+([1-4])(?:\s+-?[1-3])?(?:\s+terastallize)?$/.exec(choices[slot]);
        const a = before.active[slot], b = after.active[slot];
        const pokemon = before.side?.pokemon?.[slot];
        const index = choice ? Number(choice[1]) - 1 : -1;
        const move = a?.moves?.[index], revealed = b?.moves?.[index];
        if (!choice || a?.maybeDisabled !== true || b?.maybeDisabled ||
                move?.disabled !== false || revealed?.disabled !== true ||
                move.move !== match[2] || pokemon?.active !== true || typeof pokemon.ident !== 'string' ||
                pokemon.ident.replace(/^p[1-4]: /, '') !== match[1]) continue;
        slots.push(slot);
        delete a.maybeDisabled; delete b.maybeDisabled;
        if (a.maybeLocked === true && b.maybeLocked === undefined) delete a.maybeLocked;
        move.disabled = true;
        if (move.disabledSource === undefined && revealed.disabledSource === '') delete revealed.disabledSource;
    }
    // complete request equality after removing the revealed restriction
    return slots.length === 1 && require('node:util').isDeepStrictEqual(before, after) ?
        {classification: 'move_availability_disclosure', confirmed_move_slots: slots} : null;
}

function annotateChoiceDisclosure(previous, rejection, updated) {
    const classification = choiceDisclosure(previous, rejection, updated);
    if (classification) Object.assign(rejection, classification,
        {disclosure_evidence: {version: 1, before: structuredClone(previous), after: structuredClone(updated)}});
}

function verifiedChoiceDisclosure(rejection) {
    const evidence = rejection?.disclosure_evidence;
    if (evidence?.version !== 1) return false;
    // evidence recomputed instead of trusting a classification label
    let classification;
    try { classification = choiceDisclosure(evidence.before, rejection, evidence.after); }
    catch { return false; }
    if (!classification || classification.classification !== rejection.classification) return false;
    const key = classification.classification === 'trap_disclosure' ? 'confirmed_trap_slots' : 'confirmed_move_slots';
    return require('node:util').isDeepStrictEqual(classification[key], rejection[key]);
}

function battleFailureReason(error) {
    const message = String(error?.message || error || '');
    const normalized = message.toLowerCase();
    if (normalized.includes('counterfactual action rank is unavailable')) {
        return 'counterfactual_rank_unavailable';
    }
    if (normalized.includes('timeout')) return 'battle_timeout';
    if (message.includes('showdown_client exited')) return 'agent_process_error';
    return 'battle_error';
}

async function summarizeFailureLog(filePath) {
    const summary = {
        choice_rejections_recovered: 0,
        choice_rejection_reasons: {},
        logged_attempt_failures: 0,
        logged_failure_reasons: {},
        highest_attempt: -1,
    };
    if (!fs.existsSync(filePath)) return summary;
    const rejectionKeys = new Set();
    const failedAttempts = new Map();
    const input = fs.createReadStream(filePath, {encoding: 'utf8'});
    const lines = readline.createInterface({input, crlfDelay: Infinity});
    for await (const line of lines) {
        if (!line.trim()) continue;
        let record;
        try {
            record = JSON.parse(line);
        } catch (_) {
            continue;
        }
        if (Number.isSafeInteger(record.attempt)) {
            summary.highest_attempt = Math.max(summary.highest_attempt, record.attempt);
        }
        if (record.type === 'attempt_failure' && Number.isSafeInteger(record.attempt)) {
            failedAttempts.set(record.attempt, record.reason || 'unknown');
        } else if (record.type === 'choice_rejection_recovered') {
            rejectionKeys.add(JSON.stringify([
                record.attempt,
                record.action_rank,
                record.role,
                record.player,
                record.request_id,
                record.command,
                record.message,
                record.reason,
            ]));
        }
    }
    for (const reason of failedAttempts.values()) {
        ++summary.logged_attempt_failures;
        summary.logged_failure_reasons[reason] =
            (summary.logged_failure_reasons[reason] || 0) + 1;
    }
    for (const key of rejectionKeys) {
        const reason = JSON.parse(key)[7] || 'other_choice_rejection';
        ++summary.choice_rejections_recovered;
        summary.choice_rejection_reasons[reason] =
            (summary.choice_rejection_reasons[reason] || 0) + 1;
    }
    return summary;
}

function emptyManifest(options) {
    return {
        schema_version: 7,
        status: 'running',
        run_name: options.runName,
        format: options.format,
        checkpoint: options.checkpoint,
        opponent_checkpoint: options.opponentCheckpoint,
        requested_pairs: options.pairs,
        min_repeats_per_action: options.minRepeatsPerAction,
        max_repeats_per_action: options.maxRepeatsPerAction,
        adaptive_repeat_step: options.adaptiveRepeatStep,
        adaptive_confidence: options.adaptiveConfidence,
        action_semantic_dim: options.requiredActionSemanticDim,
        seed: options.seed,
        decision_min: options.decisionMin,
        decision_max: options.decisionMax,
        battle_timeout_seconds: options.battleTimeoutSeconds,
        resource_limits: {
            outer_concurrency: options.concurrency,
            branch_concurrency: options.branchConcurrency,
            max_agent_processes: options.maxAgentProcesses,
            agent_omp_threads: options.agentOmpThreads,
            max_system_memory_percent: options.maxSystemMemoryPercent,
            max_system_cpu_percent: options.maxSystemCpuPercent,
            resource_check_seconds: options.resourceCheckSeconds,
            launch_stagger_ms: options.launchStaggerMilliseconds,
            failure_message_limit_bytes: options.failureMessageLimitBytes,
        },
        attempts: 0,
        completed_pairs: 0,
        invalid_attempts: 0,
        invalid_reasons: {},
        choice_rejections_recovered: 0,
        choice_rejection_reasons: {},
        logged_attempt_failures: 0,
        logged_failure_reasons: {},
        rank0_better: 0,
        rank1_better: 0,
        equal_returns: 0,
        confidence_stops: 0,
        maximum_repeat_stops: 0,
        retained_branch_battles: 0,
        elapsed_seconds: 0,
        pairs: [],
    };
}

function assertResumeCompatible(manifest, options) {
    for (const [key, expected] of [
        ['schema_version', 7],
        ['run_name', options.runName], ['format', options.format],
        ['checkpoint', options.checkpoint], ['opponent_checkpoint', options.opponentCheckpoint],
        ['seed', options.seed], ['decision_min', options.decisionMin],
        ['decision_max', options.decisionMax],
        ['min_repeats_per_action', options.minRepeatsPerAction],
        ['max_repeats_per_action', options.maxRepeatsPerAction],
        ['adaptive_repeat_step', options.adaptiveRepeatStep],
        ['adaptive_confidence', options.adaptiveConfidence],
        ['action_semantic_dim', options.requiredActionSemanticDim],
        ['battle_timeout_seconds', options.battleTimeoutSeconds],
    ]) {
        if (manifest[key] !== expected) {
            throw new Error(`resume mismatch for ${key}: ${manifest[key]} != ${expected}`);
        }
    }
}

function choiceFromRecord(record) {
    return {
        action: record.action,
        action2: record.action2,
        slot0_target: record.slot0_target_index,
        slot1_target: record.slot1_target_index,
    };
}

function pairEntryFromRecords(filename, attempt, records) {
    if (records.length !== 2) return null;
    const byRank = new Map(records.map(record => [record.action_rank, record]));
    const rank0 = byRank.get(0);
    const rank1 = byRank.get(1);
    if (!rank0 || !rank1 || rank0.type !== 'counterfactual_sample' ||
            rank1.type !== 'counterfactual_sample' ||
            rank0.pair_id !== rank1.pair_id ||
            rank0.decision_index !== rank1.decision_index ||
            !Number.isFinite(rank0.target_value) || !Number.isFinite(rank1.target_value)) {
        return null;
    }
    return {
        pair_id: rank0.pair_id,
        attempt,
        file: `pairs/${filename}`,
        decision_index: rank0.decision_index,
        rank0_return: rank0.target_value,
        rank1_return: rank1.target_value,
        rank0_returns: Array.isArray(rank0.rollout_returns)
            ? rank0.rollout_returns : [rank0.target_value],
        rank1_returns: Array.isArray(rank1.rollout_returns)
            ? rank1.rollout_returns : [rank1.target_value],
        rank0_variance: Number(rank0.rollout_variance) || 0,
        rank1_variance: Number(rank1.rollout_variance) || 0,
        continuation_seeds: Array.isArray(rank0.continuation_seeds)
            ? rank0.continuation_seeds : [],
        action_semantic_dim: Array.isArray(rank0.action_semantics)
            ? rank0.action_semantics.length : 0,
        repeats_used: Array.isArray(rank0.rollout_returns)
            ? rank0.rollout_returns.length : 1,
        adaptive_confidence: Number(rank0.paired_preference_confidence) || 0,
        adaptive_stop_reason: rank0.rollout_stop_reason || 'legacy_fixed_repeats',
        rank0_choice: choiceFromRecord(rank0),
        rank1_choice: choiceFromRecord(rank1),
    };
}

function summarizeCounterfactualSignal(pairs, minimumRepeatsPerAction) {
    let usablePairs = 0;
    let treatmentComparisons = 0;
    let treatmentDisagreements = 0;
    let controlComparisons = 0;
    let controlDisagreements = 0;
    let directionVotes = 0;
    let agreeingDirectionVotes = 0;
    let reliablePairs = 0;
    let varianceSum = 0;
    let squaredGapSum = 0;
    let absoluteGapSum = 0;
    let samplingNoiseSum = 0;
    const pairedDisagreementLifts = [];

    for (const pair of pairs) {
        const rank0 = Array.isArray(pair.rank0_returns) ? pair.rank0_returns : [];
        const rank1 = Array.isArray(pair.rank1_returns) ? pair.rank1_returns : [];
        const count = Math.min(rank0.length, rank1.length);
        if (count < 2 || rank0.some(value => !Number.isFinite(value)) ||
                rank1.some(value => !Number.isFinite(value))) continue;

        const rank0Mean = mean(rank0);
        const rank1Mean = mean(rank1);
        const rank0Variance = sampleVariance(rank0, rank0Mean);
        const rank1Variance = sampleVariance(rank1, rank1Mean);
        const gap = rank0Mean - rank1Mean;
        let positive = 0;
        let negative = 0;
        let pairTreatmentDisagreements = 0;
        let pairControlComparisons = 0;
        let pairControlDisagreements = 0;

        ++usablePairs;
        varianceSum += rank0Variance + rank1Variance;
        squaredGapSum += gap * gap;
        absoluteGapSum += Math.abs(gap);
        samplingNoiseSum += (rank0Variance + rank1Variance) / count;

        for (let repeat = 0; repeat < count; ++repeat) {
            ++treatmentComparisons;
            if (rank0[repeat] !== rank1[repeat]) {
                ++treatmentDisagreements;
                ++pairTreatmentDisagreements;
            }
            if (rank0[repeat] > rank1[repeat]) ++positive;
            else if (rank1[repeat] > rank0[repeat]) ++negative;
        }
        for (const returns of [rank0, rank1]) {
            for (let left = 0; left < returns.length; ++left) {
                for (let right = left + 1; right < returns.length; ++right) {
                    ++controlComparisons;
                    ++pairControlComparisons;
                    if (returns[left] !== returns[right]) {
                        ++controlDisagreements;
                        ++pairControlDisagreements;
                    }
                }
            }
        }
        pairedDisagreementLifts.push(
            pairTreatmentDisagreements / count -
            pairControlDisagreements / pairControlComparisons);

        const nonTiedVotes = positive + negative;
        if (nonTiedVotes > 0) {
            directionVotes += nonTiedVotes;
            agreeingDirectionVotes += Math.max(positive, negative);
        }
        if (nonTiedVotes >= 2 && Math.max(positive, negative) / nonTiedVotes >= 0.75 &&
                Math.abs(gap) > 0) {
            ++reliablePairs;
        }
    }

    const treatmentDisagreementRate = treatmentComparisons > 0
        ? treatmentDisagreements / treatmentComparisons : 0;
    const controlDisagreementRate = controlComparisons > 0
        ? controlDisagreements / controlComparisons : 0;
    const meanSquaredGap = usablePairs > 0 ? squaredGapSum / usablePairs : 0;
    const samplingNoiseVariance = usablePairs > 0 ? samplingNoiseSum / usablePairs : 0;
    const estimatedEffectVariance = Math.max(0, meanSquaredGap - samplingNoiseVariance);
    const noiseRms = Math.sqrt(samplingNoiseVariance);
    const effectRms = Math.sqrt(estimatedEffectVariance);
    const zeroNoiseFloor = noiseRms <= Number.EPSILON;
    const signalToNoiseRatio = zeroNoiseFloor ? null : effectRms / noiseRms;
    const reliablePairRate = usablePairs > 0 ? reliablePairs / usablePairs : 0;
    const disagreementLift = treatmentDisagreementRate - controlDisagreementRate;
    const pairedLiftMean = pairedDisagreementLifts.length > 0
        ? mean(pairedDisagreementLifts) : 0;
    const pairedLiftStandardError = pairedDisagreementLifts.length > 1
        ? Math.sqrt(sampleVariance(pairedDisagreementLifts) /
            pairedDisagreementLifts.length)
        : 0;
    const pairedLiftLower95 = pairedLiftMean - 1.96 * pairedLiftStandardError;
    const pairedLiftUpper95 = pairedLiftMean + 1.96 * pairedLiftStandardError;
    const enoughEvidence = usablePairs >= 30 && minimumRepeatsPerAction >= 2;
    const effectAboveNoise = zeroNoiseFloor
        ? effectRms > 0
        : signalToNoiseRatio >= 1.25;
    const signalAboveNoise = enoughEvidence && effectAboveNoise &&
        pairedLiftLower95 > 0 && reliablePairRate >= 0.2;

    return {
        requested_min_repeats_per_action: minimumRepeatsPerAction,
        usable_decision_pairs: usablePairs,
        treatment_comparisons: treatmentComparisons,
        same_action_control_comparisons: controlComparisons,
        treatment_disagreement_rate: treatmentDisagreementRate,
        same_action_disagreement_rate: controlDisagreementRate,
        disagreement_rate_lift: disagreementLift,
        paired_disagreement_lift: pairedLiftMean,
        paired_disagreement_lift_standard_error: pairedLiftStandardError,
        paired_disagreement_lift_lower_95: pairedLiftLower95,
        paired_disagreement_lift_upper_95: pairedLiftUpper95,
        within_action_return_variance: usablePairs > 0
            ? varianceSum / (2 * usablePairs) : 0,
        mean_absolute_action_return_gap: usablePairs > 0
            ? absoluteGapSum / usablePairs : 0,
        mean_squared_action_return_gap: meanSquaredGap,
        sampling_noise_variance_of_action_gap: samplingNoiseVariance,
        estimated_action_effect_variance: estimatedEffectVariance,
        action_effect_rms: effectRms,
        sampling_noise_rms: noiseRms,
        signal_to_noise_ratio: signalToNoiseRatio,
        zero_noise_floor: zeroNoiseFloor,
        repeat_direction_consistency: directionVotes > 0
            ? agreeingDirectionVotes / directionVotes : 0,
        reliable_decision_pairs: reliablePairs,
        reliable_decision_rate: reliablePairRate,
        assessment: {
            enough_evidence: enoughEvidence,
            action_effect_above_noise: effectAboveNoise,
            treatment_exceeds_same_action_noise: pairedLiftLower95 > 0,
            reliable_decision_rate_sufficient: reliablePairRate >= 0.2,
            signal_above_rollout_noise: signalAboveNoise,
            verdict: !enoughEvidence
                ? 'insufficient_repeated_decisions'
                : signalAboveNoise
                    ? 'action_effect_above_rollout_noise'
                    : 'action_effect_not_separated_from_rollout_noise',
        },
    };
}

function buildSignalAudit(options, manifest) {
    const repeatHistogram = {};
    for (const pair of manifest.pairs) {
        const repeats = Number(pair.repeats_used) || 0;
        repeatHistogram[repeats] = (repeatHistogram[repeats] || 0) + 1;
    }
    return {
        diagnostic: 'counterfactual_rollout_signal_audit',
        metrics_version: 3,
        run_name: options.runName,
        format: options.format,
        checkpoint: options.checkpoint,
        opponent_checkpoint: options.opponentCheckpoint,
        seed: options.seed,
        completed_decision_pairs: manifest.completed_pairs,
        min_repeats_per_action: options.minRepeatsPerAction,
        max_repeats_per_action: options.maxRepeatsPerAction,
        adaptive_repeat_step: options.adaptiveRepeatStep,
        adaptive_confidence: options.adaptiveConfidence,
        action_semantic_dim: options.requiredActionSemanticDim,
        retained_branch_battles: manifest.retained_branch_battles,
        allocation: {
            confidence_stops: manifest.confidence_stops,
            maximum_repeat_stops: manifest.maximum_repeat_stops,
            mean_repeats_per_action: manifest.completed_pairs > 0
                ? manifest.retained_branch_battles / (2 * manifest.completed_pairs)
                : 0,
            repeat_histogram: repeatHistogram,
            confidence_correction: 'Bonferroni across sequential looks',
        },
        design: {
            prefix: 'identical battle, team, and agent seeds through the intervention',
            treatment: 'rank-zero versus rank-one under the same continuation seed',
            control: 'the same action under different continuation seeds',
        },
        metrics: summarizeCounterfactualSignal(
            manifest.pairs, options.minRepeatsPerAction),
    };
}

async function readJsonIfValid(filePath) {
    try {
        const text = await fsp.readFile(filePath, 'utf8');
        if (!text.trim()) return null;
        const value = JSON.parse(text);
        return value && typeof value === 'object' && !Array.isArray(value) ? value : null;
    } catch (_) {
        return null;
    }
}

function processIsRunning(pid) {
    if (!Number.isSafeInteger(pid) || pid <= 0) return false;
    try {
        process.kill(pid, 0);
        return true;
    } catch (error) {
        return error.code === 'EPERM';
    }
}

async function acquireRunLock(runDir) {
    const lockPath = path.join(runDir, '.counterfactual_rollout.lock');
    const token = `${process.pid}-${Date.now()}`;
    for (let attempt = 0; attempt < 2; ++attempt) {
        try {
            const handle = await fsp.open(lockPath, 'wx');
            await handle.writeFile(`${JSON.stringify({pid: process.pid, token})}\n`, 'utf8');
            await handle.sync();
            let released = false;
            return {
                async release() {
                    if (released) return;
                    released = true;
                    await handle.close();
                    const current = await readJsonIfValid(lockPath);
                    if (current?.token === token) await fsp.unlink(lockPath);
                },
            };
        } catch (error) {
            if (error.code !== 'EEXIST') throw error;
            const owner = await readJsonIfValid(lockPath);
            if (owner && processIsRunning(owner.pid)) {
                throw new Error(
                    `another counterfactual collector is already running for this run (pid ${owner.pid})`
                );
            }
            await fsp.unlink(lockPath).catch(unlinkError => {
                if (unlinkError.code !== 'ENOENT') throw unlinkError;
            });
        }
    }
    throw new Error(`could not acquire counterfactual run lock: ${lockPath}`);
}

async function recoverManifestFromPairFiles(pairDir, options, priorManifest = null) {
    const manifest = emptyManifest(options);
    const filenames = (await fsp.readdir(pairDir))
        .filter(name => /^pair_\d+\.jsonl$/.test(name))
        .sort();
    let highestAttempt = -1;
    let unreadablePairFiles = 0;

    for (const filename of filenames) {
        const attempt = Number.parseInt(filename.slice(5, -6), 10);
        highestAttempt = Math.max(highestAttempt, attempt);
        try {
            const text = await fsp.readFile(path.join(pairDir, filename), 'utf8');
            const lines = text.split(/\r?\n/).filter(line => line.trim());
            const entry = pairEntryFromRecords(
                filename, attempt, lines.map(line => JSON.parse(line)));
            if (entry && entry.action_semantic_dim === options.requiredActionSemanticDim) {
                manifest.pairs.push(entry);
            } else {
                ++unreadablePairFiles;
            }
        } catch (_) {
            ++unreadablePairFiles;
        }
    }

    manifest.pairs.sort((left, right) => left.attempt - right.attempt);
    manifest.completed_pairs = manifest.pairs.length;
    manifest.attempts = Math.max(
        highestAttempt + 1,
        Number.isSafeInteger(priorManifest?.attempts) ? priorManifest.attempts : 0
    );
    for (const pair of manifest.pairs) {
        if (pair.rank0_return > pair.rank1_return) ++manifest.rank0_better;
        else if (pair.rank1_return > pair.rank0_return) ++manifest.rank1_better;
        else ++manifest.equal_returns;
        manifest.retained_branch_battles += pair.repeats_used * 2;
        if (pair.adaptive_stop_reason === 'confidence_reached') {
            ++manifest.confidence_stops;
        } else if (pair.adaptive_stop_reason === 'maximum_reached') {
            ++manifest.maximum_repeat_stops;
        }
    }

    manifest.invalid_attempts = Math.max(0, manifest.attempts - manifest.completed_pairs);
    const knownReasons = priorManifest?.invalid_reasons;
    if (knownReasons && typeof knownReasons === 'object' && !Array.isArray(knownReasons)) {
        manifest.invalid_reasons = {...knownReasons};
    }
    const classified = Object.values(manifest.invalid_reasons)
        .reduce((total, count) => total + (Number.isSafeInteger(count) ? count : 0), 0);
    if (classified < manifest.invalid_attempts) {
        manifest.invalid_reasons.recovered_unclassified = manifest.invalid_attempts - classified;
    }
    manifest.elapsed_seconds = Number(priorManifest?.elapsed_seconds) || 0;
    manifest.choice_rejections_recovered =
        Number(priorManifest?.choice_rejections_recovered) || 0;
    if (priorManifest?.choice_rejection_reasons &&
            typeof priorManifest.choice_rejection_reasons === 'object') {
        manifest.choice_rejection_reasons = {...priorManifest.choice_rejection_reasons};
    }
    manifest.recovery = {
        recovered_at: new Date().toISOString(),
        pair_files_found: filenames.length,
        valid_pair_files: manifest.completed_pairs,
        unreadable_pair_files: unreadablePairFiles,
    };
    return manifest;
}

function formatDuration(seconds) {
    if (!Number.isFinite(seconds)) return 'unknown';
    if (seconds < 60) return `${Math.ceil(seconds)}s`;
    if (seconds < 3600) return `${Math.ceil(seconds / 60)}m`;
    return `${(seconds / 3600).toFixed(1)}h`;
}

function cpuTimes() {
    let idle = 0;
    let total = 0;
    for (const cpu of os.cpus()) {
        idle += cpu.times.idle;
        total += Object.values(cpu.times).reduce((sum, value) => sum + value, 0);
    }
    return {idle, total};
}

function cpuPercentBetween(previous, current) {
    const total = current.total - previous.total;
    const idle = current.idle - previous.idle;
    if (!(total > 0) || idle < 0) return 0;
    return Math.max(0, Math.min(100, (1 - idle / total) * 100));
}

function memoryUsedPercent() {
    const total = os.totalmem();
    return total > 0 ? (1 - os.freemem() / total) * 100 : 100;
}

function delay(milliseconds) {
    return new Promise(resolve => setTimeout(resolve, milliseconds));
}

function createResourceGate(options, dependencies = {}) {
    const readCpu = dependencies.readCpu || cpuTimes;
    const readMemory = dependencies.readMemory || memoryUsedPercent;
    const now = dependencies.now || (() => performance.now());
    const sleep = dependencies.sleep || delay;
    const log = dependencies.log || (message => console.log(message));
    const sampleMilliseconds = options.resourceCheckSeconds * 1000;
    const checkCpu = options.maxSystemCpuPercent < 100;
    let queue = Promise.resolve();
    let previousCpuTimes = checkCpu ? readCpu() : null;
    let sampledAt = now();
    let cpuPercent = null;
    let nextLaunchAt = 0;
    let lastPauseLogAt = -Infinity;

    async function wait(staggerLaunch, available = () => true) {
        const previous = queue;
        let release;
        queue = new Promise(resolve => { release = resolve; });
        await previous;
        try {
            while (true) {
                if (!available()) return false;
                const measuredAt = now();
                const memoryPercent = readMemory();
                // full sampling windows despite frequent checks from active searches
                // cached cpu readings between windows without resetting idle counters
                if (checkCpu && measuredAt - sampledAt >= sampleMilliseconds) {
                    const current = readCpu();
                    cpuPercent = cpuPercentBetween(previousCpuTimes, current);
                    previousCpuTimes = current;
                    sampledAt = measuredAt;
                }
                const memoryHigh = memoryPercent > options.maxSystemMemoryPercent;
                const cpuHigh = checkCpu && cpuPercent !== null && cpuPercent > options.maxSystemCpuPercent;
                if (!memoryHigh && checkCpu && cpuPercent === null) {
                    await sleep(Math.max(1, sampleMilliseconds - (measuredAt - sampledAt)));
                    continue;
                }
                if (!memoryHigh && !cpuHigh) break;
                if (measuredAt - lastPauseLogAt >= 10000) {
                    const reason = [memoryHigh && 'memory', cpuHigh && 'cpu'].filter(Boolean).join('+');
                    const cpuReading = !checkCpu ? 'disabled' : cpuPercent === null ? 'warming' : `${cpuPercent.toFixed(1)}%`;
                    log(
                        `[counterfactual] resource pause reason=${reason} memory=${memoryPercent.toFixed(1)}%/` +
                        `${options.maxSystemMemoryPercent}% cpu=${cpuReading}/` +
                        `${options.maxSystemCpuPercent}%`
                    );
                    lastPauseLogAt = measuredAt;
                }
                await sleep(sampleMilliseconds);
            }
            // existing process work needs capacity checks without a new launch delay
            if (staggerLaunch) {
                const stagger = nextLaunchAt - now();
                if (stagger > 0) await sleep(stagger);
                nextLaunchAt = now() + options.launchStaggerMilliseconds;
            }
        } finally { release(); }
    }
    return {waitForLaunch: () => wait(true), waitForCapacity: available => wait(false, available)};
}

function limitUtf8(text, maximumBytes) {
    const value = String(text || '');
    const encoded = Buffer.from(value, 'utf8');
    if (encoded.length <= maximumBytes) {
        return {text: value, originalBytes: encoded.length, truncated: false};
    }
    return {
        text: `${encoded.subarray(0, maximumBytes).toString('utf8')}\n...[truncated]`,
        originalBytes: encoded.length,
        truncated: true,
    };
}

async function combinePairFiles(runDir, manifest) {
    const temporary = path.join(runDir, 'counterfactual_action_batch.jsonl.tmp');
    const output = path.join(runDir, 'counterfactual_action_batch.jsonl');
    const pairs = [...manifest.pairs].sort((left, right) => left.attempt - right.attempt);
    await fsp.writeFile(temporary, '', 'utf8');
    for (const pair of pairs) {
        const content = await fsp.readFile(path.join(runDir, pair.file), 'utf8');
        await fsp.appendFile(temporary, content, 'utf8');
    }
    await fsp.rename(temporary, output);
    return output;
}

async function collect(
    sim,
    options,
    runDir,
    pairDir,
    manifestPath,
    summaryPath,
    signalAuditPath,
    failureLogPath
) {
    let manifest = emptyManifest(options);
    if (options.resume && fs.existsSync(manifestPath)) {
        let priorManifest = await readJsonIfValid(manifestPath);
        let recoverySource = 'manifest';
        if (!priorManifest) {
            priorManifest = await readJsonIfValid(`${manifestPath}.bak`);
            recoverySource = priorManifest ? 'backup' : 'pair files';
        }
        if (priorManifest) assertResumeCompatible(priorManifest, options);
        manifest = await recoverManifestFromPairFiles(pairDir, options, priorManifest);
        manifest.recovery.source = recoverySource;
        manifest.status = 'running';
        console.log(
            `[counterfactual] resume source=${recoverySource} ` +
            `pairs=${manifest.completed_pairs} attempts=${manifest.attempts} ` +
            `unreadable_pair_files=${manifest.recovery.unreadable_pair_files}`
        );
    } else if (!options.resume && fs.existsSync(manifestPath)) {
        throw new Error(`run already exists; use --resume true or a new run name: ${runDir}`);
    }

    const existingFailureSummary = await summarizeFailureLog(failureLogPath);
    manifest.choice_rejections_recovered =
        existingFailureSummary.choice_rejections_recovered;
    manifest.choice_rejection_reasons =
        existingFailureSummary.choice_rejection_reasons;
    manifest.logged_attempt_failures = existingFailureSummary.logged_attempt_failures;
    manifest.logged_failure_reasons = existingFailureSummary.logged_failure_reasons;
    if (existingFailureSummary.highest_attempt >= manifest.attempts) {
        manifest.attempts = existingFailureSummary.highest_attempt + 1;
        manifest.invalid_attempts = Math.max(
            manifest.invalid_attempts,
            manifest.attempts - manifest.completed_pairs
        );
    }

    const initialElapsed = Number(manifest.elapsed_seconds) || 0;
    const startedAt = Date.now();
    const maximumAttempts = options.pairs * options.maxAttemptMultiplier;
    const resourceGate = createResourceGate(options);
    let nextAttempt = manifest.attempts;
    let writeLock = Promise.resolve();
    let resultsSinceCheckpoint = 0;
    console.log(
        `[counterfactual] resource limits outer=${options.concurrency} ` +
        `branches=${options.branchConcurrency} agents<=${options.maxAgentProcesses} ` +
        `omp_threads=${options.agentOmpThreads} ` +
        `memory<=${options.maxSystemMemoryPercent}% cpu<=${options.maxSystemCpuPercent}% ` +
        `launch_stagger=${options.launchStaggerMilliseconds}ms`
    );

    async function recordResult(attempt, result) {
        const previous = writeLock;
        let release;
        writeLock = new Promise(resolve => { release = resolve; });
        await previous;
        try {
            manifest.attempts = Math.max(manifest.attempts, attempt + 1);
            for (const rejection of result.choiceRejections || []) {
                const reason = choiceRejectionReason(rejection.message);
                await appendJsonLineDurably(failureLogPath, {
                    type: 'choice_rejection_recovered',
                    attempt,
                    reason,
                    ...rejection,
                });
                ++manifest.choice_rejections_recovered;
                manifest.choice_rejection_reasons[reason] =
                    (manifest.choice_rejection_reasons[reason] || 0) + 1;
            }
            if (!result.valid) {
                const failureMessage = limitUtf8(
                    result.message || result.reason,
                    options.failureMessageLimitBytes
                );
                await appendJsonLineDurably(failureLogPath, {
                    type: 'attempt_failure',
                    attempt,
                    reason: result.reason,
                    message: failureMessage.text,
                    message_truncated: failureMessage.truncated,
                    original_message_bytes: failureMessage.originalBytes,
                });
                ++manifest.invalid_attempts;
                manifest.invalid_reasons[result.reason] =
                    (manifest.invalid_reasons[result.reason] || 0) + 1;
                ++manifest.logged_attempt_failures;
                manifest.logged_failure_reasons[result.reason] =
                    (manifest.logged_failure_reasons[result.reason] || 0) + 1;
            } else if (manifest.completed_pairs < options.pairs) {
                const filename = `pairs/pair_${String(attempt).padStart(6, '0')}.jsonl`;
                const pairPath = path.join(runDir, filename);
                const records = `${result.records.map(record => JSON.stringify(record)).join('\n')}\n`;
                await writeTextAtomic(pairPath, records);
                manifest.pairs.push({
                    pair_id: result.pairId,
                    attempt,
                    file: filename,
                    decision_index: result.decisionIndex,
                    rank0_return: result.rank0Return,
                    rank1_return: result.rank1Return,
                    rank0_returns: result.rank0Returns,
                    rank1_returns: result.rank1Returns,
                    rank0_variance: sampleVariance(result.rank0Returns, result.rank0Return),
                    rank1_variance: sampleVariance(result.rank1Returns, result.rank1Return),
                    repeats_used: result.rank0Returns.length,
                    adaptive_confidence: result.adaptiveConfidence,
                    adaptive_stop_reason: result.adaptiveStopReason,
                    rank0_choice: result.choice0,
                    rank1_choice: result.choice1,
                });
                ++manifest.completed_pairs;
                manifest.retained_branch_battles += result.rank0Returns.length * 2;
                if (result.adaptiveStopReason === 'confidence_reached') {
                    ++manifest.confidence_stops;
                } else {
                    ++manifest.maximum_repeat_stops;
                }
                if (result.rank0Return > result.rank1Return) ++manifest.rank0_better;
                else if (result.rank1Return > result.rank0Return) ++manifest.rank1_better;
                else ++manifest.equal_returns;
            }
            const elapsed = initialElapsed + (Date.now() - startedAt) / 1000;
            manifest.elapsed_seconds = elapsed;
            if (++resultsSinceCheckpoint >= options.manifestCheckpointResults) {
                await writeJsonAtomic(manifestPath, manifest);
                resultsSinceCheckpoint = 0;
            }
            const newPairs = Math.max(1, manifest.completed_pairs);
            const remaining = Math.max(0, options.pairs - manifest.completed_pairs);
            const eta = elapsed * remaining / newPairs;
            console.log(
                `[counterfactual] pairs=${manifest.completed_pairs}/${options.pairs} ` +
                `attempts=${manifest.attempts}/${maximumAttempts} invalid=${manifest.invalid_attempts} ` +
                `mean_repeats=${manifest.completed_pairs > 0
                    ? (manifest.retained_branch_battles / (2 * manifest.completed_pairs)).toFixed(1)
                    : '0.0'} ` +
                `elapsed=${formatDuration(elapsed)} eta=${formatDuration(eta)}`
            );
        } finally {
            release();
        }
    }

    async function worker() {
        while (manifest.completed_pairs < options.pairs) {
            const attempt = nextAttempt++;
            if (attempt >= maximumAttempts) return;
            try {
                await recordResult(
                    attempt,
                    await runPair(sim, options, resourceGate, attempt)
                );
            } catch (error) {
                const reason = battleFailureReason(error);
                await recordResult(attempt, {
                    valid: false,
                    reason,
                    message: String(error.stack || error.message || error),
                });
                console.error(`[counterfactual] attempt=${attempt} failed: ${error.message}`);
            }
        }
    }

    await Promise.all(Array.from({length: options.concurrency}, () => worker()));
    await writeLock;
    const finalFailureSummary = await summarizeFailureLog(failureLogPath);
    manifest.choice_rejections_recovered = finalFailureSummary.choice_rejections_recovered;
    manifest.choice_rejection_reasons = finalFailureSummary.choice_rejection_reasons;
    manifest.logged_attempt_failures = finalFailureSummary.logged_attempt_failures;
    manifest.logged_failure_reasons = finalFailureSummary.logged_failure_reasons;
    manifest.status = manifest.completed_pairs >= options.pairs ? 'completed' : 'insufficient_valid_pairs';
    const batchPath = await combinePairFiles(runDir, manifest);
    const summary = {
        ...manifest,
        batch_path: batchPath,
        failure_log_path: failureLogPath,
        return_disagreement_pairs: manifest.rank0_better + manifest.rank1_better,
        return_disagreement_rate: manifest.completed_pairs > 0
            ? (manifest.rank0_better + manifest.rank1_better) / manifest.completed_pairs
            : 0,
        elapsed_seconds: initialElapsed + (Date.now() - startedAt) / 1000,
    };
    const signalAudit = buildSignalAudit(options, manifest);
    summary.signal_audit_path = signalAuditPath;
    summary.signal_above_rollout_noise =
        signalAudit.metrics.assessment.signal_above_rollout_noise;
    await writeJsonAtomic(manifestPath, manifest);
    await writeJsonAtomic(summaryPath, summary);
    await writeJsonAtomic(signalAuditPath, signalAudit);
    console.log(
        `[counterfactual] status=${manifest.status} ` +
        `signal=${signalAudit.metrics.assessment.verdict} ` +
        `batch=${batchPath} summary=${summaryPath} audit=${signalAuditPath}`
    );
    if (manifest.status !== 'completed') process.exitCode = 1;
}

async function main(argv = process.argv.slice(2)) {
    const options = resolveOptions(argv);
    const sim = require(path.join(SHOWDOWN_DIR, 'dist', 'sim'));
    const runDir = path.join(REPO_ROOT, 'matches', 'runs', options.runName);
    const pairDir = path.join(runDir, 'pairs');
    const manifestPath = path.join(runDir, `${options.runName}_counterfactual_manifest.json`);
    const summaryPath = path.join(runDir, `${options.runName}_counterfactual_summary.json`);
    const signalAuditPath = path.join(runDir, `${options.runName}_signal_audit.json`);
    const failureLogPath = path.join(runDir, 'counterfactual_failures.jsonl');
    await fsp.mkdir(runDir, {recursive: true});
    const runLock = await acquireRunLock(runDir);
    try {
        await fsp.mkdir(pairDir, {recursive: true});
        await collect(
            sim, options, runDir, pairDir, manifestPath, summaryPath,
            signalAuditPath, failureLogPath);
    } finally {
        await runLock.release();
    }
}

if (require.main === module) {
    main().catch(error => {
        console.error(`[counterfactual] ${error.stack || error.message}`);
        process.exitCode = 1;
    });
}

module.exports = {
    annotateChoiceDisclosure,
    verifiedChoiceDisclosure,
    AgentProcess,
    adaptiveRolloutDecision,
    appendJsonLineDurably,
    battleFailureReason,
    buildSignalAudit,
    buildCounterfactualSample,
    choicesDiffer,
    choiceRejectionReason,
    trapDisclosureSlots,
    continuationSeed,
    cpuPercentBetween,
    createResourceGate,
    drivePlayer,
    equalPrefix,
    acquireRunLock,
    inferenceSeed,
    limitUtf8,
    mix32,
    pairEntryFromRecords,
    parseToml,
    readJsonIfValid,
    recoverManifestFromPairFiles,
    seedTuple,
    summarizeCounterfactualSignal,
    summarizeFailureLog,
    writeJsonAtomic,
    writeTextAtomic,
};
