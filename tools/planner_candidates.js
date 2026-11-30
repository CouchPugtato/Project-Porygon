'use strict';

const {createHash} = require('node:crypto');

function identity(value) {
    return createHash('sha256').update(JSON.stringify(value)).digest('hex');
}

function parameterDistance(left, right) {
    let distance = 0;
    for (const entry of left) {
        const other = right.find(candidate => candidate.key === entry.key)?.set;
        if (!other) { distance += 32; continue; }
        for (const field of ['species', 'nature', 'ability', 'item', 'teraType'])
            if (entry.set[field] !== other[field]) ++distance;
        for (const field of ['ivs', 'evs']) for (const stat of ['hp', 'atk', 'def', 'spa', 'spd', 'spe'])
            distance += Math.abs((entry.set[field]?.[stat] || 0) - (other[field]?.[stat] || 0)) / (field === 'ivs' ? 31 : 252);
        for (let slot = 0; slot < 4; ++slot)
            if (entry.set.moves?.[slot] !== other.moves?.[slot]) ++distance;
    }
    return distance;
}

class CandidatePool {
    constructor() {
        this.entries = [];
        this.bytes = 0;
        this.selections = new Map();
    }

    retain(candidate) {
        if (!Number.isFinite(candidate.loss) || candidate.loss < 0 ||
                !Number.isInteger(candidate.matched_boundaries) || candidate.matched_boundaries < 0 ||
                candidate.matched_boundaries > 127 || candidate.steps.length < candidate.matched_boundaries)
            throw new Error('candidate requires a finite loss and a bounded matching prefix');
        // retained commands and draws without simulator state from another build
        // matching prefixes without failed continuations
        const entry = structuredClone({sets: candidate.sets, seed: candidate.seed, loss: candidate.loss,
            matched_boundaries: candidate.matched_boundaries,
            steps: candidate.steps.slice(0, candidate.matched_boundaries)});
        entry.build_key = identity(entry.sets);
        entry.history_key = identity(entry.steps);
        entry.key = `${entry.build_key}/${entry.history_key}`;
        entry.bytes = Buffer.byteLength(JSON.stringify(entry));
        if (entry.bytes > 512 * 1024) return false;
        const previous = this.entries.find(saved => saved.key === entry.key);
        if (previous && previous.loss <= entry.loss) return false;
        const ranked = [...this.entries.filter(saved => saved.key !== entry.key), entry]
            .sort((a, b) => b.matched_boundaries - a.matched_boundaries || a.loss - b.loss);
        const retained = [ranked.shift()];
        let bytes = retained[0].bytes;
        // strongest prefixes with room for different builds and histories
        while (ranked.length && retained.length < 4) {
            const diverse = retained.length < 2 ? 0 :
                ranked.findIndex(saved => !retained.some(other => other.build_key === saved.build_key));
            const [next] = ranked.splice(diverse < 0 ? 0 : diverse, 1);
            if (bytes + next.bytes > 512 * 1024) continue;
            retained.push(next); bytes += next.bytes;
        }
        this.entries = retained;
        this.bytes = bytes;
        for (const key of this.selections.keys())
            if (!retained.some(saved => saved.key === key)) this.selections.delete(key);
        return retained.some(saved => saved.key === entry.key);
    }

    choose(sets) {
        if (!this.entries.length) return null;
        // nearby explanations before unrelated histories
        const ranked = [...this.entries].sort((a, b) => parameterDistance(sets, a.sets) - parameterDistance(sets, b.sets) ||
            b.matched_boundaries - a.matched_boundaries || a.loss - b.loss);
        const nearest = parameterDistance(sets, ranked[0].sets);
        const alternatives = ranked.filter(entry => parameterDistance(sets, entry.sets) === nearest);
        alternatives.sort((a, b) => (this.selections.get(a.key) || 0) - (this.selections.get(b.key) || 0) ||
            b.matched_boundaries - a.matched_boundaries || a.loss - b.loss);
        const chosen = alternatives[0];
        this.selections.set(chosen.key, (this.selections.get(chosen.key) || 0) + 1);
        return structuredClone(chosen);
    }
}

module.exports = {CandidatePool, parameterDistance};
