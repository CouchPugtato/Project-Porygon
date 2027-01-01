'use strict';

const { digest } = require('../tools/entity_trial');
const { canonical } = require('./expanded_actions');

function observationKey(view) {
    return digest([view.side, view.turn, view.log, view.request]);
}

class InformationTree {
    constructor(limit = 1024) {
        this.nodes = new Map();
        this.limit = limit;
        this.hits = 0;
    }

    reset() {
        this.nodes.clear();
        this.hits = 0;
    }

    advance(view) {
        const identity = observationKey(view);
        for (const [key, node] of this.nodes) {
            if (node.side !== view.side || node.turn < view.turn ||
                (node.turn === view.turn && key !== identity) ||
                view.log.some((event, index) => event !== node.log[index])) this.nodes.delete(key);
        }
        const root = this.nodes.get(identity);
        if (!root) return [];
        return [...root.actions.values()].filter(action => action.visits)
            .sort((left, right) => right.visits - left.visits || right.mean - left.mean)
            .map(action => action.command);
    }

    simulation() {
        const path = [];
        const select = (view, message, preferred) => {
            const key = observationKey(view);
            let node = this.nodes.get(key);
            if (!node) {
                if (this.nodes.size >= this.limit) this.nodes.delete(this.nodes.keys().next().value);
                node = { log: view.log.slice(), side: view.side, turn: view.turn, visits: 0, actions: new Map() };
                this.nodes.set(key, node);
            } else this.hits++;
            const legal = new Map(message.options.map((option, index) => [canonical(option.command), index]));
            const original = preferred < 0 ? message.command : message.options[preferred].command;
            const width = Math.min(5, 1 + Math.floor(Math.sqrt(node.visits)));
            const proposals = [original, message.command, ...message.options.map(option => option.command)];
            for (const command of proposals) {
                if (node.actions.size >= width) break;
                const id = canonical(command);
                if (legal.has(id) && !node.actions.has(id)) node.actions.set(id, { command, visits: 0, mean: 0 });
            }
            let best, maximum = -Infinity;
            for (const [id, action] of node.actions) {
                if (!legal.has(id)) continue;
                const score = action.visits ? action.mean + Math.sqrt(0.5 * Math.log(1 + node.visits) / action.visits) : Infinity;
                if (score > maximum) {
                    maximum = score;
                    best = { node, action, index: legal.get(id) };
                }
            }
            if (!best) return preferred;
            path.push(best);
            return best.index;
        };
        const backup = score => {
            if (!(score >= 0 && score <= 1)) throw Error('invalid search value');
            for (const { node, action } of path) {
                node.visits++;
                action.mean += (score - action.mean) / ++action.visits;
            }
            path.length = 0;
        };
        return { select, backup, reject: () => path.pop() };
    }
}

module.exports = { InformationTree, observationKey };
