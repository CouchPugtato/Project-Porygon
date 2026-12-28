'use strict';

const { StrategyBoard, strategic, threats } = require('./strategy_features');
const { reserve } = require('./defense');
const { value } = require('./strategy_value');

const sum = values => values.reduce((total, number) => total + number, 0);
const maximum = values => Math.max(0, ...values);
const average = values => sum(values) / Math.max(1, values.length);

function contributions(attacks, counters, team, opposition) {
    return team.map((member, memberIndex) => {
        const matchups = opposition.map((foe, foeIndex) => {
            const outgoing = attacks[memberIndex][foeIndex];
            const incoming = counters[foeIndex][memberIndex];
            const survives = incoming.first < member.hp;
            const pressure = Math.min(foe.hp, outgoing.best);
            const knockout = outgoing.best >= foe.hp && survives;
            const alternatives = attacks.filter((row, index) =>
                index !== memberIndex && row[foeIndex].best >= foe.hp && counters[foeIndex][index].first < team[index].hp);
            return { pressure, survives, knockout, unique: knockout && !alternatives.length,
                margin: pressure - Math.min(member.hp, incoming.best) };
        });
        const unique = matchups.filter(matchup => matchup.unique).length;
        const danger = maximum(counters.map(row => row[memberIndex].first));
        return {
            unique,
            vulnerable: Number(member.hp <= danger),
            expendable: Number(!unique && !matchups.some(matchup => matchup.knockout)),
            strength: average(matchups.map(matchup => matchup.margin)),
            safe: average(matchups.map(matchup => Number(matchup.survives))),
            pressure: average(matchups.map(matchup => matchup.pressure)),
            knockout: average(matchups.map(matchup => Number(matchup.knockout)))
        };
    });
}

function teamSummary(members, activeCount) {
    const active = members.slice(0, activeCount);
    const bench = members.slice(activeCount);
    return [
        sum(members.map(member => member.unique)),
        sum(active.map(member => member.unique * member.vulnerable)),
        sum(active.map(member => member.expendable * member.vulnerable)),
        maximum(bench.map(member => member.strength)),
        maximum(members.map(member => member.strength)),
        average(members.map(member => member.strength)),
        average(members.map(member => member.safe)),
        average(members.map(member => member.pressure)),
        average(members.map(member => member.knockout))
    ];
}

function remainingResources(request, active, bench, opposingTeam) {
    const moves = request.active.flatMap((slot, index) =>
        request.side.pokemon[index]?.condition.endsWith('fnt') ? [] : slot?.moves ?? []);
    const remaining = moves.filter(move => !move.disabled && move.pp > 0);
    const teraReady = request.active.some(slot => slot?.canTerastallize);
    const reserves = request.side.pokemon.filter(member => !member.active && !member.condition.endsWith('fnt'));
    return [
        remaining.length / 8,
        remaining.filter(move => move.pp <= 2).length / 8,
        average(remaining.map(move => move.pp / Math.max(1, move.maxpp || move.pp))),
        Number(teraReady) * maximum(bench.map(member => member.hp)),
        Number(teraReady) * reserves.filter(member => member.moves.length && member.teraType).length / 4,
        Number(teraReady) - opposingTeam.tera,
        active.filter(member => member.item).length / 2,
        bench.filter(member => member.item).length / 4
    ];
}

function features(view, network) {
    const board = new StrategyBoard();
    for (const line of view.log) if (line) board.event(line);
    const { request } = view;
    const baseline = strategic(board, request);
    const score = value(network, { x: baseline });
    const [own, foe] = board.view(request);
    const active = own.active.map((member, index) => ({
        ...member, item: request.side.pokemon[index].item, ability: request.side.pokemon[index].ability,
        moves: (request.active[index]?.moves ?? []).filter(move => !move.disabled && move.pp !== 0).map(move => move.id)
    })).filter(member => member.hp > 0);
    const bench = request.side.pokemon.filter(member => !member.active && !member.condition.startsWith('0 ')).map(reserve);
    const opponents = foe.active.filter(member => member?.hp > 0);
    const revealed = [...foe.seen.values()].filter(member => member.hp > 0 && !foe.active.includes(member));
    const allies = active.concat(bench);
    const enemies = opponents.concat(revealed.map(member => ({ ...member, boosts: {} })));
    const attacks = threats(board, allies, enemies, own, foe, false);
    const counters = threats(board, enemies, allies, foe, own, true);
    const friendly = teamSummary(contributions(attacks, counters, allies, enemies), active.length);
    const hostile = teamSummary(contributions(counters, attacks, enemies, allies), opponents.length);
    const ownSide = request.side.id;
    const opponentSide = ownSide === 'p1' ? 'p2' : 'p1';
    const pressure = friendly[7] - hostile[7];
    const windows = ['tailwind', 'reflect', 'lightscreen', 'auroraveil'].flatMap(effect => {
        const ours = board.remaining(effect, ownSide);
        const theirs = board.remaining(effect, opponentSide);
        return [ours * friendly[7] - theirs * hostile[7],
            Number(ours > 0 && ours <= 0.25) - Number(theirs > 0 && theirs <= 0.25)];
    });
    const remaining = remainingResources(request, active, bench, foe);
    const coverage = enemies.length / Math.max(1, foe.alive);
    const extra = [...friendly, ...hostile, ...remaining, ...windows, pressure * board.remaining('trickroom'),
        coverage, average(enemies.map(member => Math.min(4, member.moves.length) / 4)),
        pressure * coverage, Number(own.alive <= 2 || foe.alive <= 2)];
    if (![score, ...extra].every(Number.isFinite)) throw Error('invalid matchup features');
    return { score, baseline, extra };
}

module.exports = { features, contributions, teamSummary };
