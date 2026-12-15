'use strict';

const fs = require('node:fs/promises');
const path = require('node:path');
const {spawn, execFile} = require('node:child_process');
const {promisify} = require('node:util');
const {createHash} = require('node:crypto');
const {AgentProcess, acquireRunLock, createResourceGate, writeJsonAtomic} = require('./counterfactual_rollout');
const {playGame, hashFile} = require('./tactical_teacher_smoke');
const {computeComparison} = require('./hybrid_benchmark');
const {TeamValidator} = require('../external/pokemon-showdown/dist/sim/team-validator');
const sim = require('../external/pokemon-showdown/dist/sim');

const root = path.resolve(__dirname, '..');
const reference = path.join(root, 'models/runs/run_0275_tactical_student_1000/tactical_student_dataset_epoch003.chk');
const executable = path.join(root, 'build-local/entity', process.platform === 'win32' ? 'entity_trial.exe' : 'entity_trial');
const run = promisify(execFile);
const options = {cwd: root, windowsHide: true, env: {...process.env, PORYGON_OMP_THREADS: '1'}};
const gate = createResourceGate({maxSystemMemoryPercent: 65, maxSystemCpuPercent: 65,
    resourceCheckSeconds: 2, launchStaggerMilliseconds: 250});
const digest = value => createHash('sha256').update(JSON.stringify(value)).digest('hex');

function member(species, ability, moves) {
    return {species, ability, level: 80, moves: moves.split(' '), nature: 'Serious', evs: {hp: 1}};
}

// hand authored teams with no hidden choice restrictions
const teams = [
    [member('Charizard', 'Blaze', 'Flamethrower AirSlash Protect DragonPulse'),
        member('Raichu', 'Static', 'Thunderbolt GrassKnot Protect QuickAttack'),
        member('Blastoise', 'Torrent', 'Surf IceBeam Protect WaterPulse')],
    [member('Venusaur', 'Overgrow', 'EnergyBall SludgeBomb Protect EarthPower'),
        member('Arcanine', 'Intimidate', 'Flamethrower ExtremeSpeed Protect Crunch'),
        member('Vaporeon', 'WaterAbsorb', 'WaterPulse IceBeam Protect ShadowBall')],
    [member('Gardevoir', 'Telepathy', 'Psychic ShadowBall Protect DazzlingGleam'),
        member('Dragonite', 'InnerFocus', 'DragonClaw FirePunch Protect AquaTail'),
        member('Jolteon', 'VoltAbsorb', 'Thunderbolt ShadowBall Protect QuickAttack')],
    [member('Espeon', 'Synchronize', 'Psychic ShadowBall Protect DazzlingGleam'),
        member('Lapras', 'ShellArmor', 'IceBeam WaterPulse Protect Thunderbolt'),
        member('Flareon', 'FlashFire', 'FireFang QuickAttack Protect Bite')],
];

const task = {
    format: 'gen9doublescustomgame@@@!teampreview', teams,
    training: [[0, 1], [1, 0]], evaluation: [[2, 3], [3, 2]],
    objective: {gamma: 1, lambda: 0.95, clip: 0.2, value: 0.5, entropy: 0.001, lr: 0.00003,
        gradient_clip: 1, max_kl: 0.05, epochs: 2, window: 16, minibatch: 'episode', reward: 'terminal'},
    opponent: 'random', invalid: 'stop', promotion: false,
    features: {
        field: 'all global and both side fields in observation_flatten order and scaling',
        decision: 'all 28 legal action flags',
        pokemon: 'known active active_slot fainted revealed hp_frac status_id boosts and all volatile fields',
        categorical: 'type1 type2 species item ability tera_type with all six knowledge modes',
        move: 'known disabled knowledge mode pp fraction move id and move type id',
        ordering: 'own request order and opponent public reconstruction order',
    },
};

async function identity() {
    const validator = new TeamValidator('gen9doublesou');
    for (const team of teams) {
        const errors = validator.validateTeam(structuredClone(team));
        if (errors) throw new Error(errors.join('\n'));
    }
    const files = ['tools/entity_trial.js', 'tools/tactical_teacher_smoke.js', 'tools/counterfactual_rollout.js',
        'tools/hybrid_benchmark.js', 'src/ppo_surrogate.h', 'build-fresh/showdown_client.exe',
        'external/pokemon-showdown/dist/sim/battle.js', 'external/pokemon-showdown/dist/sim/battle-stream.js',
        'external/pokemon-showdown/dist/sim/tools/random-player-ai.js', 'CMakeLists.txt'];
    for (const directory of ['data', 'src']) {
        for (const name of (await fs.readdir(directory)).sort()) {
            if (directory === 'data' ? name.endsWith('.txt') :
                /^(trial_|entity_|observation|action_mapper|raw_battle_state|id_tables|runtime_protocol|request_parser|event_parser|target_context|inference_engine|artifact_io|state_value).*\.[ch]$/.test(name))
                files.push(directory + '/' + name);
        }
    }
    const hashes = {executable: await hashFile(executable), tactical_reference: await hashFile(reference)};
    for (const file of files) hashes[file] = await hashFile(path.join(root, file));
    return {task, hashes};
}

async function native(...args) {
    await gate.waitForLaunch();
    const started = performance.now();
    const {stdout} = await run(executable, args.map(String), {...options, timeout: 90000});
    return {...JSON.parse(stdout), seconds: (performance.now() - started) / 1000};
}

function targetingStats(trace, limit) {
    let request, count = 0, damaging = 0, partner = 0;
    for (const row of trace) {
        if (row.type === 'request') request = row.payload;
        if (row.type !== 'decision_accepted' || count++ >= limit) continue;
        for (const [slot, part] of row.command.replace('/choose ', '').split(', ').entries()) {
            const match = /^move (\d+)(?: terastallize)?(?: (-?[12]))?$/.exec(part);
            if (!match || !match[2]) continue;
            const move = request?.active?.[slot]?.moves?.[Number(match[1]) - 1];
            if (!move || sim.Dex.moves.get(move.id || move.move).category === 'Status') continue;
            damaging++;
            if (Number(match[2]) === -(2 - slot)) partner++;
        }
    }
    return {explicitly_targeted_damaging_moves: damaging, damaging_partner_targets: partner};
}

async function battle(checkpoint, contract, sequence, seed, index, training, opponent = 'random', schedule = null) {
    const pair = schedule?.pair ?? (training ? task.training : task.evaluation)[Math.floor(index / 2) % 2];
    const sides = index % 2 ? [...pair].reverse() : pair;
    const trace = [];
    let decisions = 0;
    let kernelSeconds = 0;
    class Player extends AgentProcess {
        launch() {
            return spawn(executable, ['agent', checkpoint, String(this.inferenceSeed), sequence, contract], options);
        }
        pushMessage(message) {
            if (message.type === 'episode_complete') {
                decisions = message.decisions;
                kernelSeconds = message.kernel_seconds;
            }
            super.pushMessage(message);
        }
    }
    await gate.waitForLaunch();
    const start = performance.now();
    const game = await playGame(sim, {seed, format: task.format, tactical_teacher: false,
        battle_timeout_seconds: 60}, index, {
        opponent, matchedTeams: true, teams: sides.map(i => sim.Teams.pack((schedule?.teams ?? teams)[i])),
        agentFactory: (_, seeds, side) => [0, 1].map(i => i === side ?
            new Player(checkpoint, seeds.inference[side], null, 1, false, line => trace.push(JSON.parse(line))) :
            opponent === 'random' ? null : new AgentProcess(reference, seeds.inference[i], null, 1, true)),
    });
    game.decisions = decisions;
    game.opponent = opponent;
    game.kernel_seconds = kernelSeconds;
    game.seconds = (performance.now() - start) / 1000;
    game.teams = sides;
    game.seed = seed;
    game.targeting = targetingStats(trace, decisions);
    if (game.status !== 'completed' || game.choice_rejections.length || !decisions ||
        trace.filter(row => row.type === 'decision_accepted').length !== decisions) {
        const error = new Error(game.error || 'invalid controlled battle');
        error.failure = {game, trace};
        throw error;
    }
    return {game, trace};
}

async function read(file) {
    try { return JSON.parse(await fs.readFile(file, 'utf8')); }
    catch (error) { if (error.code !== 'ENOENT') throw error; }
}

async function publish(file, state) {
    await writeJsonAtomic(file, {state, checksum: digest(state)});
}

function verify(saved, contract) {
    if (!saved || saved.checksum !== digest(saved.state) || saved.state.contract !== contract)
        throw new Error('incompatible trial resume');
    const state = saved.state;
    let decisions = 0;
    for (const [index, row] of state.training.entries()) {
        decisions += row.update.accepted;
        if (row.game.index !== index || row.update.consumed !== decisions || row.update.updates !== 2 * (index + 1))
            throw new Error('inconsistent training cursor');
    }
    if (decisions !== state.consumed) throw new Error('inconsistent decision count');
    return state;
}

async function cycle(directory, plan, family, seed, deadline) {
    const prefix = path.join(directory, family + '_' + seed);
    const manifest = prefix + '.json';
    const contract = digest({plan, family, seed});
    const saved = await read(manifest);
    let state = saved && verify(saved, contract);
    if (state && await hashFile(state.checkpoint) !== state.sha256) throw new Error('checkpoint changed');
    if (!state) {
        const checkpoint = prefix + '_initial.bin';
        const model = await native('init', family, seed, checkpoint, contract);
        state = {family, seed, contract, model, checkpoint, sha256: await hashFile(checkpoint),
            consumed: 0, training_seconds: 0, training: [], before: [], after: []};
        await publish(manifest, state);
    }

    async function evaluate(phase) {
        for (let job = state[phase].length; job < plan.eval_games * plan.opponents.length; job++) {
            if (Date.now() + 150000 >= deadline) throw new Error('trial time budget reached');
            const i = job % plan.eval_games;
            const opponent = plan.opponents[Math.floor(job / plan.eval_games)];
            const bank = plan.eval_seeds[Math.floor(i / 4) % plan.eval_seeds.length];
            const {game} = await battle(state.checkpoint, contract, '-', bank, i, false, opponent);
            game.profile = family;
            state[phase].push(game);
            await publish(manifest, state);
            if ((job + 1) % 10 === 0) console.log(family, seed, phase,
                (job + 1) + '/' + plan.eval_games * plan.opponents.length, 'evaluation games');
        }
    }

    await evaluate('before');
    if (plan.milestones?.includes(state.consumed)) {
        const phase = 'at_' + state.consumed;
        state[phase] ??= [];
        await evaluate(phase);
    }
    while (!state.cutoff && state.consumed < plan.decisions) {
        if (Date.now() + 150000 >= deadline) throw new Error('trial time budget reached');
        const started = performance.now();
        const index = state.training.length;
        const sequence = prefix + '_' + index + '.seq';
        const next = prefix + '_slot' + index % 2 + '.bin';
        const {game, trace} = await battle(state.checkpoint, contract, sequence, seed + 10000, index, true);
        await writeJsonAtomic(sequence + '.json', {behavior: state.sha256, game, trace});
        const milestone = plan.milestones?.find(value => value > state.consumed) || plan.decisions;
        const update = await native('update', state.checkpoint, sequence, next, milestone - state.consumed);
        if (update.episode !== game.decisions || update.consumed !== state.consumed + update.accepted ||
            update.updates !== 2 * (index + 1) || !Number.isFinite(update.kl)) throw new Error('inconsistent update');
        const sha256 = await hashFile(next);
        const sequenceHash = await hashFile(sequence);
        const elapsed = (performance.now() - started) / 1000;
        if (plan.training_seconds && state.training_seconds + elapsed > plan.training_seconds) {
            state.cutoff = {index, elapsed, excluded_decisions: update.accepted};
            await publish(manifest, state);
            break;
        }
        state.training_seconds += elapsed;
        state.training.push({game, update, targeting: targetingStats(trace, update.accepted),
            behavior: state.sha256, sequence_sha256: sequenceHash});
        state.checkpoint = next;
        state.sha256 = sha256;
        state.consumed = update.consumed;
        if (plan.milestones?.includes(state.consumed) || plan.preset === 'learning' && state.consumed === plan.decisions) {
            const snapshot = prefix + '_decisions' + state.consumed + '.bin';
            await fs.copyFile(next, snapshot + '.tmp');
            const handle = await fs.open(snapshot + '.tmp', 'r+');
            try { await handle.sync(); } finally { await handle.close(); }
            await fs.rename(snapshot + '.tmp', snapshot);
            state.snapshots ??= [];
            state.snapshots.push({decisions: state.consumed, checkpoint: snapshot, sha256});
        }
        await publish(manifest, state);
        console.log(family, seed, state.consumed + '/' + plan.decisions, 'decisions', update.seconds.toFixed(2) + 's');
        if (plan.milestones?.includes(state.consumed)) {
            const phase = 'at_' + state.consumed;
            state[phase] ??= [];
            await publish(manifest, state);
            await evaluate(phase);
        }
    }
    await evaluate('after');
    return state;
}

async function main(name, preset) {
    if (!/^run_[0-9]+_[a-z0-9_]+$/.test(name) || !['smoke', 'pilot', 'timed', 'learning'].includes(preset))
        throw new Error('usage: node tools/entity_trial.js run_NUMBER_NAME smoke|pilot|timed|learning');
    const directory = path.join(root, 'models/diagnostics', name);
    await fs.mkdir(directory, {recursive: true});
    const lock = await acquireRunLock(directory);
    try {
        const file = path.join(directory, 'plan.json');
        const plan = {preset, identity: await identity(), seeds: preset === 'smoke' ? [46301] : [46401, 46402, 46403],
            decisions: preset === 'learning' ? 5000 : preset === 'smoke' ? 8 : preset === 'pilot' ? 32 : 2048,
            milestones: preset === 'learning' ? [1000, 2500] : [],
            training_seconds: preset === 'timed' ? 12 : null,
            opponents: preset === 'smoke' ? ['random'] : ['random', 'tactical'],
            eval_games: preset === 'learning' ? 40 : preset === 'smoke' ? 4 : 8,
            eval_seeds: preset === 'smoke' ? [66301] : [66401, 76401],
            cap_seconds: preset === 'learning' ? 7200 : preset === 'smoke' ? 300 : 1200};
        const prior = await read(file);
        if (prior && digest(prior) !== digest(plan)) throw new Error('trial identity changed');
        if (!prior) await writeJsonAtomic(file, plan);
        const deadline = Date.now() + 1000 * plan.cap_seconds;
        const results = [], paired = {};
        for (const seed of plan.seeds) for (const family of preset === 'learning' ? ['entity'] : ['entity', 'flat']) {
            const state = await cycle(directory, plan, family, seed, deadline);
            (paired[seed] ??= []).push(...(preset === 'learning' ?
                [...state.before.map(game => ({...game, profile: 'initial'})),
                    ...state.after.map(game => ({...game, profile: 'trained'}))] : state.after));
            for (const opponent of plan.opponents) {
                const wins = phase => state[phase].filter(game =>
                    game.opponent === opponent && game.result.result === 'win').length;
                results.push({family, seed, opponent, parameters: state.model.parameters, decisions: state.consumed,
                    seconds: state.training_seconds, games: state.training.length,
                    before: wins('before'), after: wins('after'), eval_games: plan.eval_games});
            }
        }
        for (const seed of plan.seeds) paired[seed] = preset === 'learning' ?
            computeComparison(paired[seed], 'initial', 'trained') :
            computeComparison(paired[seed], 'flat', 'entity');
        await writeJsonAtomic(path.join(directory, 'results.json'), {results, paired});
        console.table(results);
    } catch (error) {
        if (error.failure) await writeJsonAtomic(path.join(directory, 'failure.json'), error.failure);
        throw error;
    } finally { await lock.release(); }
}

if (require.main === module) main(...process.argv.slice(2)).catch(error => {
    console.error(error);
    process.exitCode = 1;
});

module.exports = {battle, cycle, identity, task, verify, targetingStats, native, read, publish, digest};
