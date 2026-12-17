'use strict';

const path = require('node:path');
const {spawn} = require('node:child_process');
const readline = require('node:readline');
const {once} = require('node:events');
const {AgentProcess,inferenceSeed,verifiedChoiceDisclosure} = require('../tools/counterfactual_rollout');
const {playGame} = require('../tools/tactical_teacher_smoke');
const {task} = require('../tools/entity_trial');
const {actions} = require('../tools/entity_scale');
const {matchup} = require('../tools/entity_teams');
const sim = require('../external/pokemon-showdown/dist/sim');

const root = path.resolve(__dirname, '..');
const executable = path.join(root, 'build-local/performance', process.platform === 'win32' ? 'resident.exe' : 'resident');
const kernel = path.join(__dirname, 'decoder.ptx');
const teacher = path.join(root, 'models/runs/run_0275_tactical_student_1000/tactical_student_dataset_epoch003.chk');

class Resident {
    constructor(model, slots, mode, uuid, options = {}) {
        if (!['cpu','cuda','mixed'].includes(mode) || (mode !== 'cpu' && !uuid)) throw Error('invalid backend');
        const env = {...process.env, OMP_NUM_THREADS: String(slots), OMP_WAIT_POLICY: 'PASSIVE'};
        delete env.PORYGON_COACH_FILE;
        delete env.PORYGON_COACH_SPAN;
        if (options.coach) {
            const {file,start,budget}=options.coach;
            if (mode!=='cpu' || !file || !Number.isSafeInteger(start) || start<0 ||
                !Number.isSafeInteger(budget) || budget<1) throw Error('invalid imitation schedule');
            env.PORYGON_COACH_FILE=file;
            env.PORYGON_COACH_SPAN=start+' '+budget+' '+(options.coach.focused??0);
        }
        if (uuid) env.CUDA_VISIBLE_DEVICES = uuid;
        this.audit = options.audit;
        this.mixInference = options.mixInference;
        const args = [model.checkpoint,model.contract,String(slots),mode,kernel];
        if (options.temperature !== undefined || options.variant !== undefined) args.push(String(options.temperature ?? 1));
        if (options.variant !== undefined) args.push(String(options.variant));
        this.child = spawn(options.executable ?? executable, args,
            {cwd: root, env, windowsHide: true});
        this.pending = new Map();
        this.errors = '';
        this.child.stderr.on('data', data => {this.errors = (this.errors + data).slice(-2048);});
        this.child.stdin.on('error', error => this.fail(error));
        this.child.on('error', error => this.fail(error));
        this.child.on('exit', code => {
            if (code !== 0 || this.pending.size) this.fail(Error('worker exited ' + code + ' ' + this.errors));
        });
        const lines = readline.createInterface({input: this.child.stdout});
        lines.on('line', line => {
            try {
                const space = line.indexOf(' ');
                const slot = Number(line.slice(0, space));
                const message = JSON.parse(line.slice(space + 1));
                const pending = this.pending.get(slot);
                if (!pending || pending.type !== message.type) throw Error('unexpected worker message ' + line);
                this.pending.delete(slot);
                pending.resolve(message);
            } catch (error) { this.fail(error); }
        });
    }
    fail(error) {
        this.failure ??= error;
        for (const waiter of this.pending.values()) waiter.reject(this.failure);
        this.pending.clear();
        this.child.kill();
    }
    send(line) {
        if (this.failure) throw this.failure;
        if (/[\r\n]/.test(line)) throw Error('multiline worker message');
        this.child.stdin.write(line + '\n');
    }
    receive(slot, type, line) {
        if (this.failure) return Promise.reject(this.failure);
        if (this.pending.has(slot)) throw Error('duplicate worker request');
        return new Promise((resolve, reject) => {
            const timeout = setTimeout(() => this.fail(Error('timeout waiting for ' + type)), 90000);
            this.pending.set(slot, {type, resolve: value => {clearTimeout(timeout); resolve(value);},
                reject: error => {clearTimeout(timeout); reject(error);}});
            if (line) this.send(line);
        });
    }
    async close() {
        if (this.child.exitCode !== null || this.child.signalCode !== null) return;
        const done = once(this.child, 'close');
        this.child.stdin.end('quit\n');
        await done;
        if (this.failure) throw this.failure;
    }
    player(slot, seed, trace, finish) {
        let ended = false;
        return {
            start: () => this.receive(slot, 'ready', 'begin ' + slot + ' ' + seed),
            send: payload => {
                // showdown can append debug events after the final knockout
                if (ended && payload.type === 'event') return;
                if (ended) throw Error('unexpected message after battle end ' + payload.type);
                if (payload.type === 'battle_end') ended = true;
                if (trace && payload.type==='decision_rejected') {
                    const index=trace.findLastIndex(row=>row.type==='request' && row.request_id===payload.request_id);
                    if (index>=0) trace.splice(index,1);
                }
                if (trace && (payload.type === 'request' || payload.type === 'decision_accepted' ||
                    (this.audit && payload.type === 'event'))) trace.push(payload);
                this.send(slot + ' ' + JSON.stringify(payload));
            },
            nextMessage: async type => {
                const msg = await this.receive(slot, type);
                if (type === 'episode_complete' && finish) finish(msg);
                return msg;
            },
            terminate() {},
            async close() {},
        };
    }
    async game(slot, teams, split, seed, index, opponent, history, assigned) {
        const pair = teams === null ? null : assigned ? [...assigned] : matchup(split, index);
        if (pair && index % 2) pair.reverse();
        const trace = [];
        let episode;
        const game = await playGame(sim, {seed, format: pair ? task.format : 'gen9randomdoublesbattle', tactical_teacher: false,
            battle_timeout_seconds: 60}, index, {
            opponent, matchedTeams: true, teams: pair?.map(i => sim.Teams.pack(teams[i])),
            agentFactory: (_, seeds, side) => [0,1].map(i => {
                if (i === side) {
                    const rng = this.mixInference ? pairedSeed(seed,index) : seeds.inference[i];
                    return this.player(slot, rng, trace, msg => {episode = msg;});
                }
                if (opponent === 'random') return null;
                if (opponent === 'historical') return history.player(slot, pair ? seeds.inference[i] : inferenceSeed(seed,Math.floor(index/2),1)||1);
                if (opponent !== 'tactical') throw Error('unknown opponent');
                return new AgentProcess(teacher, seeds.inference[i], null, 1, true);
            }),
        });
        if (game.status !== 'completed' || game.choice_rejections.some(r=>pair || !verifiedChoiceDisclosure(r)) || !episode?.decisions ||
            trace.filter(row => row.type === 'decision_accepted').length !== episode.decisions)
            throw Error(game.error || game.cleanup_error || 'invalid game ' + index + ' ' + JSON.stringify(game.choice_rejections));
        return {...game, teams: pair, opponent, seed, decisions: episode.decisions, inference: episode.kernel_seconds,
            actions: actions(trace, episode.decisions), audit: this.audit?.(trace)};
    }
}

// independent first draws with a shared stream for mirrored battles
function pairedSeed(seed,index) {
    return inferenceSeed(seed,Math.floor(index/2),0) || 1;
}

module.exports = {Resident, executable, kernel, teacher, pairedSeed};
