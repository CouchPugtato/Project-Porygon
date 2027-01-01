'use strict';

const { spawn } = require('node:child_process');
const { createInterface } = require('node:readline');
const { InvalidBranch } = require('./rollout_pair');
const { Dex } = require('../external/pokemon-showdown/dist/sim');
const { StrategyBoard, threats } = require('./strategy_features');
const { estimate } = require('./forecast');
const { reserve } = require('./defense');
const { canonical } = require('./expanded_actions');

const guards = new Set(['protect', 'detect', 'banefulbunker', 'spikyshield', 'silktrap', 'burningbulwark', 'kingsshield']);
const control = new Set(['tailwind', 'trickroom', 'icywind', 'electroweb', 'thunderwave', 'bulldoze']);
const interrupts = new Set(['taunt', 'encore', 'haze', 'clearsmog', 'fakeout']);
const boosts = new Set(['swordsdance', 'nastyplot', 'bellydrum', 'quiverdance', 'dragondance', 'calmmind', 'bulkup']);

function tacticalScorer() {
    const child = spawn('build-local/throughput/tactical_pairs.exe', [], { windowsHide: true });
    const lines = createInterface({ input: child.stdout })[Symbol.asyncIterator]();
    const closed = new Promise(resolve => child.once('close', resolve));
    let failed = false;
    const stop = () => { failed = true; child.kill(); };
    child.on('error', stop);
    child.stdin.on('error', stop);
    return {
        async score(input, count) {
            if (failed || child.exitCode !== null) throw new InvalidBranch('tactical scorer unavailable');
            const timeout = setTimeout(stop, 800);
            try {
                child.stdin.write(input + '\n');
                const scores = [];
                for (let index = 0; index < count; index++) {
                    const line = await lines.next();
                    if (line.done || failed) throw new InvalidBranch('tactical scorer interrupted');
                    scores.push(line.value);
                }
                return scores;
            } finally {
                clearTimeout(timeout);
            }
        },
        async close() {
            child.stdin.end();
            const timeout = setTimeout(stop, 1500);
            try { await closed; } finally { clearTimeout(timeout); }
        }
    };
}

async function rankPairs(view, commands, scorer, includeActions = false) {
    const { request } = view;
    const board = new StrategyBoard();
    for (const line of view.log) if (line) board.event(line);
    const [own, opponent] = board.view(request);
    const foes = opponent.active.filter(member => member?.hp > 0);
    if (!foes.length || !commands.length || commands.some(command => !command.includes(','))) return [];
    const danger = member => {
        if (!member?.hp) return 0;
        const incoming = threats(board, foes, [member], opponent, own, true);
        return Math.min(1, Math.max(...incoming.map(row => row[0].best)) / member.hp);
    };
    const active = own.active.map((member, slot) => ({ ...member,
        moves: request.side.pokemon[slot].moves,
        item: request.side.pokemon[slot].item, ability: request.side.pokemon[slot].ability }));
    const bench = request.side.pokemon.map(member => member.active || member.condition.endsWith('fnt') ? null : reserve(member));
    const team = active.concat(bench.slice(2));
    const viable = team.filter(member => member?.hp > 0);
    const routes = threats(board, viable, foes, own, opponent, false);
    const essential = new Set();
    for (const [target, foe] of foes.entries()) {
        const counters = viable.filter((member, index) => routes[index][target].best >= foe.hp);
        if (counters.length === 1) essential.add(counters[0]);
    }
    const exposure = active.map(danger);
    const setup = foes.some(member => member.moves.some(move => boosts.has(move)) ||
        ['atk', 'spa', 'spe'].some(stat => member.boosts[stat] > 0));
    const cache = new Map();
    function describe(part, slot) {
        const key = slot + part;
        if (cache.has(key)) return cache.get(key);
        const [kind, number, target] = part.split(' ');
        const user = active[slot];
        const move = kind === 'move' ? Dex.moves.get(request.active[slot]?.moves[number - 1]?.id) : null;
        const tera = part.includes('terastallize');
        const teraType = request.active[slot]?.canTerastallize;
        const protect = guards.has(move?.id);
        const redirect = ['followme', 'ragepowder'].includes(move?.id);
        const spread = ['allAdjacentFoes', 'allAdjacent'].includes(move?.target);
        const switching = kind === 'switch';
        const remaining = switching ? danger(bench[number - 1]) :
            protect ? 0 : tera ? danger({ ...user, types: [teraType] }) : exposure[slot] ?? 0;
        const hits = [0, 1].map(index => {
            const foe = opponent.active[index];
            if (!foe?.hp || !move?.basePower || (!spread && Number(target) !== index + 1)) return 0;
            const multiplier = tera && move.type === teraType ? (user.types.includes(teraType) ? 4 / 3 : 1.5) : 1;
            return estimate(board, user, foe, move, opponent, foes.length) * multiplier *
                (typeof move.accuracy === 'number' ? move.accuracy / 100 : 1);
        });
        const ally = active[1 - slot];
        const friendly = ally?.hp && move?.target === 'allAdjacent' ? estimate(board, user, ally, move, own) : 0;
        const support = control.has(move?.id) ? 0.38 : interrupts.has(move?.id) && setup ? 0.48 : 0;
        const features = [...hits, exposure[slot] ?? 0, remaining, Number(move?.priority > 0), support, friendly,
            Number(protect), Number(redirect), Number(switching), Number(tera), Number(move?.id === 'helpinghand')];
        const kindLabel = switching ? remaining === 0 ? 'immunity' : 'switch' : protect ? 'guard' :
            redirect ? 'redirect' : support ? 'control' : tera ? remaining < exposure[slot] ? 'defensiveTera' :
            'offensiveTera' : spread ? 'spread' : move?.priority > 0 ? 'priority' : 'attack';
        const exposed = switching ? bench[number - 1] : user;
        const result = { features, kind: kindLabel, critical: essential.has(exposed) && remaining >= 0.9 };
        cache.set(key, result);
        return result;
    }
    const pairs = commands.map(command => canonical(command).split(/,\s*/).map(describe));
    const health = [0, 1].map(index => opponent.active[index]?.hp ?? 0);
    const input = [commands.length, ...health, ...pairs.flatMap(pair => pair.flatMap(action => action.features))].join(' ');
    const service = scorer ?? tacticalScorer();
    let scores;
    try { scores = await service.score(input, commands.length); }
    finally { if (!scorer) await service.close(); }
    if (scores.length !== commands.length) throw Error('incomplete tactical ranking');
    return scores.map((line, index) => {
        const [score, knocked, focus] = line.split(' ').map(Number);
        const kind = knocked === 2 ? 'double' : focus ? 'focus' :
            pairs[index].find(action => action.kind !== 'attack')?.kind ?? 'attack';
        return { command: commands[index], score, knocked, kind,
            ...(includeActions ? { actions: pairs[index] } : {}), exposed: pairs[index].some(action => action.critical) };
    }).sort((left, right) => right.score - left.score);
}

module.exports = { rankPairs, tacticalScorer };
