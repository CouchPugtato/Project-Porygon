'use strict';

const {performance} = require('node:perf_hooks');
const {isDeepStrictEqual} = require('node:util');
const {createHash} = require('node:crypto');
const {PRNG} = require('../external/pokemon-showdown/dist/sim/prng');
const {propagateWorld} = require('./planner_beliefs');
const {fitJointTransition, jointSettings} = require('./planner_joint_constraints');
const {completeMoveHistory} = require('./planner_move_completion');
const {replayStep} = require('./planner_chance');
const {repairConditionedHistory} = require('./planner_history');

function historyHash(history, count = history.observations.length) {
    return createHash('sha256').update(JSON.stringify({observations: history.observations.slice(0, count),
        own_choices: (history.own_choices || []).slice(0, Math.max(0, count - 1))})).digest('hex');
}

class TrajectoryBank {
    constructor(maxEntries = 4, maxBytes = 4 * 1024 ** 2) {
        if (!Number.isInteger(maxEntries) || maxEntries < 1 || maxEntries > 4 ||
                !Number.isInteger(maxBytes) || maxBytes < 1 || maxBytes > 4 * 1024 ** 2)
            throw new Error('bounded trajectory bank required');
        this.maxEntries = maxEntries; this.maxBytes = maxBytes; this.entries = [];
    }

    remember(paths, worlds, history) {
        const boundary = history.observations.length - 1, side = history.observations[0]?.side;
        if (!side) return;
        const opponent = side === 'p1' ? 1 : 0;
        const context = historyHash(history);
        for (const position of worlds) {
            const path = paths.get(position.state_json);
            if (!path || path.steps.length !== boundary) continue;
            // whole history witnesses retained as proposals rather than calibrated particles
            // independent full replay remains mandatory when a hidden build changes
            const state = JSON.parse(path.opening.state_json);
            const identity = createHash('sha256').update(JSON.stringify(state.sides[opponent].pokemon.map(mon => mon.set))).digest('hex');
            const bytes = Buffer.byteLength(path.opening.state_json) + Buffer.byteLength(position.state_json) +
                Buffer.byteLength(JSON.stringify(path.steps));
            if (bytes > this.maxBytes) continue;
            const entry = {identity, context, path: structuredClone(path), position, boundary, bytes};
            const old = this.entries.findIndex(saved => saved.identity === identity);
            if (old >= 0 && this.entries[old].boundary > boundary) continue;
            if (old >= 0) this.entries.splice(old, 1);
            this.entries.push(entry);
        }
        this.entries.sort((a, b) => b.boundary - a.boundary || a.identity.localeCompare(b.identity));
        while (this.entries.length > this.maxEntries || this.bytes > this.maxBytes) this.entries.pop();
    }

    get bytes() { return this.entries.reduce((sum, entry) => sum + entry.bytes, 0); }
}

class PersistentRecovery {
    constructor(options) {
        this.settings = jointSettings(options);
        this.bank = new TrajectoryBank(); this.tried = new Set();
        this.searchAttempts = 0;
        this.seconds = 0; this.nodes = 0;
        this.rng = new PRNG(this.settings.seed.join(','));
    }

    remember(beliefs) { this.bank.remember(beliefs.paths, beliefs.worlds, beliefs.history); }

    async recover(beliefs, view, acceptedOwn, gate, externallyAvailable = () => true) {
        if (!externallyAvailable()) return null;
        const boundary = beliefs.history.observations.length - 1;
        if (boundary < 1 || boundary >= this.settings.max_boundaries) return null;
        if (!isDeepStrictEqual(beliefs.history.observations.at(-1), view) ||
                !isDeepStrictEqual(beliefs.history.own_choices.at(-1), acceptedOwn))
            throw new Error('persistent recovery must match the recorded boundary and accepted choice');
        const captured = beliefs.lastFailure?.simulation_trace;
        if (!this.bank.entries.length && boundary === 1 && captured?.position) {
            // a failed first transition can still supply an exactly matched opening proposal
            const path = {opening: captured.position, steps: []};
            this.bank.remember(new Map([[captured.position.state_json, path]]), [captured.position],
                {observations: [beliefs.history.observations[0]]});
        }
        const remaining = this.settings.max_total_ms - this.seconds * 1000;
        if (this.tried.has(boundary) || remaining < 1 ||
                boundary < 1 || boundary >= this.settings.max_boundaries || !this.bank.entries.length)
            return null;
        this.tried.add(boundary);
        const started = performance.now(), parent = beliefs.history.observations.at(-2);
        const report = {boundary: boundary + 1, transition_index: boundary, turn: view.turn, stage: 'chance', verified: false, nodes: 0,
            chance_nodes: 0, fit_nodes: 0, matched_boundaries: 0, reasons: {}, witnesses: [], bank_entries: this.bank.entries.length,
            roll_diagnostics: [], investment_constraints: [], move_nodes: 0, move_completions: [],
            history_nodes: 0, history_backtracks: 0, fit_native_replays: 0,
            fit_budget_unit: this.settings.native_budget ? 'native_replays' : 'proposal_work',
            candidate_history_reuses: 0, candidate_roots: 0, candidate_time_yields: 0,
            item_conflict_proposals: 0, guided_damage_proposals: 0,
            candidate_root_diversity_peak: 0, candidate_pool_peak_entries: 0, candidate_pool_peak_bytes: 0};
        const available = () => externallyAvailable() && performance.now() - started < Math.min(remaining, this.settings.max_elapsed_ms);
        if (this.settings.move_completion) {
            const moveStarted = performance.now();
            const budget = {available: () => available() && performance.now() - moveStarted <
                    (this.settings.condition_chance ? 1000 : 250) && report.move_nodes < (this.settings.condition_chance ? 512 : 64),
                consume: () => ++report.move_nodes, condition_chance: this.settings.condition_chance,
                wait: () => gate?.waitForCapacity?.() ?? gate?.waitForLaunch?.()};
            for (const entry of this.bank.entries) {
                if (!budget.available()) break;
                const completed = await completeMoveHistory(entry.path, beliefs.history, this.settings.seed, budget);
                report.move_completions.push({verified: completed.verified, reason: completed.reason, proposals: completed.proposals});
                if (completed.verified) { report.witnesses.push(...completed.witnesses); report.stage = 'move_completion'; break; }
            }
        }
        const chanceStarted = performance.now();
        const chanceAvailable = () => available() && performance.now() - chanceStarted < 250 && report.chance_nodes < 128;
        const context = historyHash(beliefs.history, beliefs.history.observations.length - 1);
        for (const entry of this.bank.entries.filter(entry => entry.boundary === boundary - 1 && entry.context === context)) {
            if (report.witnesses.length) break;
            await (gate?.waitForCapacity?.() ?? gate?.waitForLaunch?.());
            if (!chanceAvailable()) break;
            let accepted;
            const budget = {available: chanceAvailable, consume: () => ++report.chance_nodes,
                diagnostics: report.reasons, filter_evidence: true, condition_chance: this.settings.condition_chance,
                accept: step => { accepted = step; }};
            const position = propagateWorld(entry.position, parent, acceptedOwn, view, this.rng, budget, 128);
            if (!position || !accepted) continue;
            const verified = replayStep(entry.position, accepted);
            if (!isDeepStrictEqual(verified.observations[view.side], view))
                throw new Error('persistent chance witness failed independent replay');
            report.witnesses.push({opening: entry.path.opening, steps: [...entry.path.steps, accepted], position});
            if (report.witnesses.length >= this.settings.particles) break;
        }
        // cheap verified completions do not spend a whole history search attempt
        // every stage still shares the same elapsed time and memory limits
        const searchAllowed = !report.witnesses.length && available() && this.searchAttempts < this.settings.max_attempts;
        if (searchAllowed) ++this.searchAttempts;
        report.search_attempted = searchAllowed;
        report.search_attempts = this.searchAttempts;
        if (this.settings.condition_chance && searchAllowed) {
            const historyStarted = performance.now();
            const historyTime = Math.min(750, Math.max(1, (remaining - (historyStarted - started)) / 2));
            const budget = {available: () => available() && performance.now() - historyStarted < historyTime &&
                report.history_nodes < this.settings.max_nodes,
                consume: () => ++report.history_nodes, wait: () => gate?.waitForCapacity?.() ?? gate?.waitForLaunch?.()};
            for (const entry of this.bank.entries) {
                if (!budget.available()) break;
                const repaired = await repairConditionedHistory(entry.path, beliefs.history, this.settings.seed, budget);
                report.history_backtracks += repaired.backtracks;
                if (repaired.supported) { report.witnesses = repaired.witnesses; report.stage = 'conditioned_history'; break; }
            }
        }
        if (!report.witnesses.length && available() && searchAllowed && (beliefs.lastFailure || beliefs.firstFailure)) {
            report.stage = 'history_fit';
            // allocate shorter attempts to alternate verified roots instead of unrelated random teams
            // preserve the total game budget and compare complete histories before accepting any result
            const roots = this.bank.entries.slice(0, 3);
            for (const [index, entry] of roots.entries()) {
                if (!available()) break;
                const fitNodes = this.settings.native_budget ? this.settings.max_nodes - report.fit_nodes : this.settings.max_nodes;
                if (fitNodes < 1) break;
                const time = Math.floor(Math.min(remaining, this.settings.max_elapsed_ms) - (performance.now() - started));
                if (time < 1) break;
                const failure = {history: beliefs.history, opening_position: entry.path.opening, replay_steps: entry.path.steps,
                    simulation_trace: {position: entry.path.opening, seed: this.settings.seed, expected: view,
                        choices: typeof acceptedOwn === 'string' ? {[view.side]: acceptedOwn} : {}}};
                const fitted = await fitJointTransition(failure, gate, {...this.settings,
                    max_nodes: fitNodes,
                    max_elapsed_ms: Math.max(1, Math.floor(index === 0 && roots.length > 1 ? time * 0.75 : time / (roots.length - index)))}, available);
                report.fit_nodes += (this.settings.native_budget ? fitted.native_replays : fitted.proposals) || 0;
                report.fit_native_replays += fitted.native_replays || 0;
                report.candidate_history_reuses += fitted.candidate_history_reuses || 0;
                report.candidate_roots += fitted.candidate_roots || 0;
                report.candidate_time_yields += fitted.candidate_time_yields || 0;
                report.item_conflict_proposals += fitted.item_conflict_proposals || 0;
                report.guided_damage_proposals += fitted.guided_damage_proposals || 0;
                report.candidate_root_diversity_peak = Math.max(report.candidate_root_diversity_peak,
                    fitted.candidate_distinct_roots || 0);
                report.candidate_pool_peak_entries = Math.max(report.candidate_pool_peak_entries, fitted.candidate_pool?.entries || 0);
                report.candidate_pool_peak_bytes = Math.max(report.candidate_pool_peak_bytes, fitted.candidate_pool?.bytes || 0);
                report.roll_diagnostics.push(...(fitted.roll_diagnostics || []));
                if (fitted.investment_constraints) report.investment_constraints.push(fitted.investment_constraints);
                report.matched_boundaries = Math.max(report.matched_boundaries, fitted.matched_boundaries || 0);
                if (Number.isFinite(fitted.best_loss) && (!report.best_fit || fitted.best_loss < report.best_fit.loss))
                    report.best_fit = {loss: fitted.best_loss, matched_boundaries: fitted.matched_boundaries || 0,
                        mismatch: fitted.best_mismatch, focused_proposals: fitted.focused_proposals || 0,
                        focused_speed_proposals: fitted.focused_speed_proposals || 0,
                        focused_ability_proposals: fitted.focused_ability_proposals || 0,
                        joint_anchor_proposals: fitted.joint_anchor_proposals || 0,
                        joint_anchor_improvements: fitted.joint_anchor_improvements || 0,
                        build_history_searches: fitted.build_history_searches || 0,
                        build_history_nodes: fitted.build_history_nodes || 0,
                        build_history_improvements: fitted.build_history_improvements || 0,
                        build_history_matches: fitted.build_history_matches || 0,
                        mechanical_proposals: fitted.mechanical_proposals || 0, coupled_proposals: fitted.coupled_proposals || 0};
                const reason = fitted.best_mismatch?.kind || fitted.reason || fitted.assessment;
                report.reasons[reason] = (report.reasons[reason] || 0) + 1;
                if (fitted.validation_gate_passed) { report.witnesses = fitted.witnesses; break; }
            }
        }
        report.verified = report.witnesses.length > 0;
        report.search_limit_reached = !report.verified && this.searchAttempts >= this.settings.max_attempts;
        if (report.verified) report.matched_boundaries = boundary;
        report.nodes = report.chance_nodes + report.fit_nodes + report.move_nodes + report.history_nodes;
        report.seconds = (performance.now() - started) / 1000;
        this.seconds += report.seconds; this.nodes += report.nodes;
        return report;
    }
}

module.exports = {TrajectoryBank, PersistentRecovery};
