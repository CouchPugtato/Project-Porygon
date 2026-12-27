'use strict';

const { Dex } = require('../external/pokemon-showdown/dist/sim');
const { canonical } = require('./expanded_actions');
const { decide } = require('./defense');
const { defensiveOption, teraOption } = require('./reply_mix');
const { restorePosition } = require('../tools/position_simulator');
const { observeBeliefs } = require('../tools/belief_state');

const protectMoves = new Set([
    'protect',
    'detect',
    'spikyshield',
    'kingsshield',
    'burningbulwark',
    'banefulbunker',
    'silktrap',
    'obstruct',
]);
const rosterKey = (identifier) => identifier.replace(/^(p[12])[ab]: /, '$1: ');

function semantic(request, command) {
    const parts = canonical(command).split(/,\s*/);
    if (parts.length === 1 && request.active.length === 2) {
        if (request.side.pokemon[0].condition.endsWith('fnt')) parts.unshift('pass');
        else parts.push('pass');
    }
    return parts
        .map((part, slotIndex) => {
            const [kind, slotNumber, target] = part.split(' ');
            if (kind === 'pass') return 'pass';
            if (kind === 'switch')
                return 'switch ' + Dex.toID(request.side.pokemon[slotNumber - 1].details.split(',')[0]);
            const move = request.active[slotIndex]?.moves[slotNumber - 1]?.id;
            if (!move) throw Error('move missing from sampled request');
            return [move, Number(target) || 0, Number(part.includes('terastallize'))].join(' ');
        })
        .join(',');
}

function profile(view) {
    const history = { moves: 0, guard: 0, swaps: 0, spread: 0, seen: new Map(), order: [] };
    let previous = null,
        turn = 0,
        trickRoom = false,
        unreliableOrder = false;
    for (const line of view.log) {
        const [, event, actor = '', move = '', target = ''] = line.split('|');
        if (event === 'turn') {
            turn = Number(actor);
            previous = null;
        }
        if (event === '-fieldstart' && actor.includes('Trick Room')) trickRoom = true;
        if (event === '-fieldend' && actor.includes('Trick Room')) trickRoom = false;
        if (
            /Tailwind|After You|Quash|Quick Claw|Custap Berry|Protosynthesis|Quark Drive/.test(line) ||
            ((event === '-boost' || event === '-unboost') && move === 'spe')
        )
            unreliableOrder = true;
        if (actor.startsWith(view.side)) {
            if (event === 'move') previous = null;
            continue;
        }
        if (!/^p[12][ab]: /.test(actor)) continue;
        if (event === 'switch' && turn && Number(target.split('/')[0]) > 0) history.swaps++;
        if (event !== 'move' || line.includes('[from]')) continue;
        const moveId = Dex.toID(move),
            name = rosterKey(actor),
            moveData = Dex.moves.get(moveId);
        history.moves++;
        if (protectMoves.has(moveId)) history.guard++;
        if (moveData.target?.startsWith('allAdjacent')) history.spread++;
        if (!history.seen.has(name)) history.seen.set(name, new Set());
        history.seen.get(name).add(moveId);
        if (
            !unreliableOrder &&
            previous &&
            moveData.priority === 0 &&
            previous.name !== name &&
            moveData.category !== 'Status'
        )
            history.order.push(trickRoom ? [name, previous.name] : [previous.name, name]);
        previous = moveData.priority === 0 && moveData.category !== 'Status' ? { name } : null;
    }
    if (unreliableOrder) history.order = [];
    return history;
}

function flags(command) {
    const parts = command.split(',').map((part) => part.split(' '));
    const [left, right] = parts;
    return {
        switch: parts.some((action) => action[0] === 'switch'),
        protect: parts.some((action) => protectMoves.has(action[0])),
        tera: parts.some((action) => action[2] === '1'),
        focus: ['1', '2'].includes(left[1]) && left[1] === right?.[1],
        spread: parts.some((action) => Dex.moves.get(action[0]).target?.startsWith('allAdjacent')),
    };
}

// only legal options from a sampled opponent request enter the joint softmax
function options(board, request, message, data, history, worldIndex, seed) {
    let ranks = [];
    const decision = decide(
        board,
        request,
        message,
        {
            ...data,
            record: (rankings) => {
                ranks = rankings;
            },
        },
        'defense'
    );
    const defense = decision?.index ?? -1;
    const attack = decide(board, request, message, data, 'attack')?.index ?? -1;
    const safe = defensiveOption(message, decision, ranks);
    const tera = teraOption(message, safe);
    const base = [defense, attack, seed % 10 === 0 ? tera : safe, -1][worldIndex % 4];
    const optionAt = (optionIndex) => (optionIndex === -1 ? message : message.options[optionIndex]);
    const optionIndices = [
        -1,
        defense,
        attack,
        safe,
        tera,
        ...ranks.map((ranking) => ranking.index),
        ...message.options.slice(0, 8).map((_, optionIndex) => optionIndex),
    ];
    const bestRank = Math.max(0, ...ranks.map((ranking) => ranking.rank));
    const actions = new Map();
    for (const optionIndex of optionIndices) {
        const option = optionAt(optionIndex);
        if (actions.has(option.command)) continue;
        const command = semantic(request, option.command);
        const actionFlags = flags(command);
        const revealedMoveCount = command
            .split(',')
            .filter((part, slotIndex) =>
                history.seen.get(request.side.pokemon[slotIndex].ident)?.has(part.split(' ')[0])
            ).length;
        const rankedOption = ranks.find((ranking) => ranking.index === optionIndex);
        const sameCommand = (otherIndex) => Number(option.command === optionAt(otherIndex).command);
        const smoothedMoveCount = history.moves + 5;
        const features = [
            sameCommand(-1),
            sameCommand(defense),
            sameCommand(attack),
            sameCommand(safe),
            sameCommand(tera),
            Number(Boolean(rankedOption)),
            rankedOption ? Math.max(-2, (rankedOption.rank - bestRank) * 5) : 0,
            Math.max(-3, Math.min(0, (option.logp - message.options[0].logp) / 3)),
            +actionFlags.switch,
            +actionFlags.protect,
            +actionFlags.tera,
            +actionFlags.focus,
            +actionFlags.spread,
            revealedMoveCount / 2,
            (actionFlags.switch * history.swaps) / smoothedMoveCount,
            (actionFlags.protect * history.guard) / smoothedMoveCount,
            (actionFlags.spread * history.spread) / smoothedMoveCount,
            (sameCommand(-1) * history.swaps) / smoothedMoveCount,
            (sameCommand(defense) * history.guard) / smoothedMoveCount,
            Number(board.turn <= 3) * sameCommand(-1),
        ];
        if (!features.every(Number.isFinite)) throw Error('invalid response input');
        actions.set(option.command, { i: optionIndex, command, x: features, base: !!sameCommand(base) });
    }
    return [...actions.values()];
}

function distribution(rows, model) {
    const scores = rows.map(
        ({ x: features }) =>
            features.reduce((sum, feature, featureIndex) => sum + feature * model.weights[featureIndex], 0) /
            model.temperature
    );
    const maxScore = Math.max(...scores);
    const unscaled = scores.map((score) => Math.exp(score - maxScore));
    const sum = unscaled.reduce((sum, weight) => sum + weight, 0);
    return unscaled.map((weight) => weight / sum);
}

function predict(rows, model, learnedFraction) {
    const probabilities = distribution(rows, model);
    return probabilities.map(
        (probability, actionIndex) =>
            learnedFraction * probability + (1 - learnedFraction) * Number(rows[actionIndex].base)
    );
}

function draw(rows, probabilities, quantile) {
    for (const [actionIndex, probability] of probabilities.entries()) {
        quantile -= probability;
        if (quantile < 0) return rows[actionIndex].i;
    }
    return rows.at(-1).i;
}

// uncertain speed comparisons are evidence only and never eliminate a legal set
function evidence(view, history, worlds, prior) {
    const facts = observeBeliefs(view).opponent.pokemon;
    return worlds.map((world) => {
        let speed = 0,
            compatibility = 0;
        if (history.order.length) {
            const battle = restorePosition(world.position, { mode: 'sample', seed: [1, 2, 3, 4] });
            try {
                const roster = new Map(
                    battle.getSide(view.side).foe.pokemon.map((pokemon) => [pokemon.fullname, pokemon])
                );
                for (const [faster, slower] of history.order) {
                    const first = roster.get(faster),
                        second = roster.get(slower);
                    if (first && second && !first.status && !second.status)
                        speed += Math.sign(first.getStat('spe') - second.getStat('spe'));
                }
            } finally {
                battle.destroy();
            }
        }
        for (const observedPokemon of facts) {
            const set = world.sets.find((entry) => entry.key === observedPokemon.key)?.set;
            const builds = prior[observedPokemon.species];
            if (!set || !builds?.length) continue;
            const matches = builds.filter(
                (build) =>
                    observedPokemon.moves.every((moveId) => build.moves.includes(moveId)) &&
                    (!observedPokemon.item?.last_revealed || observedPokemon.item.last_revealed === build.item) &&
                    (!observedPokemon.ability || observedPokemon.ability === build.ability) &&
                    (!observedPokemon.tera_type || observedPokemon.tera_type === build.tera)
            );
            if (!matches.length) continue;
            const similarity = matches.reduce(
                (sum, build) =>
                    sum +
                    Number(build.item === Dex.toID(set.item)) +
                    Number(build.ability === Dex.toID(set.ability)) +
                    Number(build.tera === Dex.toID(set.teraType)) +
                    set.moves.filter((moveId) => build.moves.includes(moveId)).length / 4,
                0
            );
            compatibility += (similarity - 2 * matches.length) / (matches.length + 3);
        }
        return { speed: Math.max(-2, Math.min(2, speed)), compatibility: Math.max(-2, Math.min(2, compatibility)) };
    });
}

function weights(worlds, factors, strength) {
    const unnormalized = worlds.map(
        (world, worldIndex) =>
            world.weight *
            Math.exp(strength * (0.4 * factors[worldIndex].speed + factors[worldIndex].compatibility))
    );
    const total = unnormalized.reduce((sum, weight) => sum + weight, 0);
    const normalized = unnormalized.map((weight) => weight / total);
    return normalized.reduce((sum, weight) => sum + weight * weight, 0) > 0.25
        ? worlds.map((world) => world.weight)
        : normalized;
}

module.exports = { semantic, profile, flags, options, distribution, predict, draw, evidence, weights };
