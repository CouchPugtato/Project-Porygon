'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const {annotateChoiceDisclosure, verifiedChoiceDisclosure, drivePlayer} = require('./counterfactual_rollout');
const {isValid, summarize} = require('./tactical_teacher_benchmark');
const {computeComparison, validateBenchmark, validateLiveResume, recordHash} = require('./hybrid_benchmark');

function fixture() {
    const before = {active: [{moves: [{id: 'splash', move: 'Splash', disabled: false}]},
        {moves: [{id: 'protect', move: 'Protect', disabled: false},
            {id: 'tailwind', move: 'Tailwind', disabled: false}], maybeDisabled: true, maybeLocked: true}],
    side: {id: 'p1', pokemon: [{ident: 'p1: Magikarp', active: true}, {ident: 'p1: Talonflame', active: true}]}};
    const after = structuredClone(before); after.update = true;
    delete after.active[1].maybeDisabled; delete after.active[1].maybeLocked;
    after.active[1].moves[0].disabled = true; after.active[1].moves[0].disabledSource = '';
    return {before, after, rejection: {player: 'RandomPolicy', command: 'move 1, move 1',
        message: "[Unavailable choice] Can't move: Talonflame's Protect is disabled"}};
}

test('verified disclosures retain evidence and opt in without changing strict historical validity', () => {
    const {before, after, rejection} = fixture(), original = structuredClone([before, after]);
    annotateChoiceDisclosure(before, rejection, after);
    assert.equal(verifiedChoiceDisclosure(rejection), true);
    assert.equal(rejection.classification, 'move_availability_disclosure');
    assert.deepEqual(rejection.confirmed_move_slots, [1]);
    assert.deepEqual([before, after], original);
    const game = {opponent: 'random', teacher_side: 'a', policy_mode: 'neural', status: 'completed',
        result: {result: 'win'}, choice_rejections: [rejection]};
    assert.equal(isValid(game), false);
    assert.equal(isValid(game, 'verified_disclosures_v1'), true);
    const summary = summarize([game], ['random'], 'verified_disclosures_v1').random;
    assert.equal(summary.valid_games, 1); assert.equal(summary.choice_rejections, 1);
    assert.equal(summary.choice_disclosures, 1);
    game.choice_rejections.push({classification: 'move_availability_disclosure', message: 'invalid target'});
    assert.equal(isValid(game, 'verified_disclosures_v1'), false);
    assert.equal(summarize([game], ['random'], 'verified_disclosures_v1').random.unverified_choice_rejections, 1);
});

test('traps also need matching uncertain requests and retained evidence before being exempted', () => {
    const before = {active: [{moves: [{id: 'protect'}]}, {moves: [{id: 'tackle'}], maybeTrapped: true}]};
    const after = structuredClone(before); delete after.active[1].maybeTrapped;
    after.active[1].trapped = true; after.update = true;
    const rejection = {command: '/choose move 1, switch 6',
        message: "|error|[Unavailable choice] Can't switch: The active Pokémon is trapped"};
    annotateChoiceDisclosure(before, rejection, after);
    assert.equal(verifiedChoiceDisclosure(rejection), true);
    assert.equal(isValid({status: 'completed', result: {result: 'win'}, choice_rejections: [rejection]},
        'verified_disclosures_v1'), true);
    rejection.confirmed_trap_slots = [0];
    assert.equal(verifiedChoiceDisclosure(rejection), false);
});

test('known restrictions unrelated state changes forged labels and missing updates are not disclosures', () => {
    for (const change of [
        f => { f.before.active[1].moves[0].disabled = true; },
        f => { delete f.before.active[1].maybeDisabled; },
        f => { delete f.after.update; },
        f => { f.after.side.id = 'p2'; },
        f => { f.after.active[1].moves[1].disabled = true; },
        f => { f.after.active[1].moves[0].id = 'splash'; },
        f => { f.rejection.command = 'move 1, move 2'; },
        f => { f.rejection.message = f.rejection.message.replace('Unavailable', 'Invalid'); },
        f => { f.rejection.message = f.rejection.message.replace('Talonflame', 'Magikarp'); },
        f => { f.rejection.message = f.rejection.message.replace('Protect', 'Tailwind'); },
    ]) {
        const f = fixture(); change(f); annotateChoiceDisclosure(f.before, f.rejection, f.after);
        assert.equal(verifiedChoiceDisclosure(f.rejection), false);
    }
    const f = fixture(); annotateChoiceDisclosure(f.before, f.rejection, f.after);
    f.rejection.disclosure_evidence.before.active[1].maybeDisabled = false;
    assert.equal(verifiedChoiceDisclosure(f.rejection), false);
    assert.equal(verifiedChoiceDisclosure({classification: 'trap_disclosure', confirmed_trap_slots: [1]}), false);
});

test('native player disclosure annotation preserves the rejected and accepted decision sequence', async () => {
    const {before, after, rejection} = fixture(); const sent = [], writes = [];
    const actions = [{action: 0, action2: 14, command: '/choose move 1, move 1'},
        {action: 0, action2: 15, command: '/choose move 1, move 2'}];
    const agent = {send(message) { sent.push(message); }, async nextMessage(type) {
        return type === 'action' ? actions.shift() : {type: 'episode_complete'};
    }};
    const stream = {async *[Symbol.asyncIterator]() {
        yield `|request|${JSON.stringify(before)}\n`;
        yield `|error|${rejection.message}\n|request|${JSON.stringify(after)}\n`;
        yield '|move|p1b: Talonflame|Tailwind\n|win|Candidate\n';
    }, async write(command) { writes.push(command); }};
    const result = await drivePlayer(stream, agent, 'availability-test', 'Candidate', 'gen9randomdoublesbattle');
    assert.deepEqual(writes, ['move 1, move 1', 'move 1, move 2']);
    assert.equal(verifiedChoiceDisclosure(result.choiceRejections[0]), true);
    assert.deepEqual(sent.filter(m => m.type.startsWith('decision_')).map(m => m.type),
        ['decision_rejected', 'decision_accepted']);
});

test('paired comparisons use their pinned validity policy rather than silently dropping disclosed blocks', () => {
    const f = fixture(); annotateChoiceDisclosure(f.before, f.rejection, f.after);
    const games = ['baseline', 'candidate'].flatMap(profile => [0, 1].map(index => ({profile, index,
        opponent: 'random', status: 'completed', result: {result: profile === 'candidate' ? 'win' : 'loss'},
        choice_rejections: profile === 'candidate' ? [f.rejection] : []})));
    assert.equal(computeComparison(games, 'baseline', 'candidate').random.matched_team_blocks, 0);
    const comparison = computeComparison(games, 'baseline', 'candidate', 1.96, 'verified_disclosures_v1').random;
    assert.equal(comparison.matched_team_blocks, 1); assert.equal(comparison.mean_score_delta, 1);
    assert.throws(() => validateBenchmark({validity_policy: 'trust_all_rejections'}), /validity policy/);
});

test('resume pins the validity rule and refuses a retained unverified rejection', () => {
    const f = fixture(); annotateChoiceDisclosure(f.before, f.rejection, f.after);
    const job = {profile: 'candidate', opponent: 'random', index: 0};
    const game = {...job, status: 'completed', result: {result: 'win'}, choice_rejections: [f.rejection]};
    game.record_hash = recordHash(game);
    const identity = {config: {validity_policy: 'verified_disclosures_v1', stop_on_invalid: true}};
    const saved = {identity, games: [game]};
    assert.equal(validateLiveResume(saved, identity, [job]), saved);
    assert.throws(() => validateLiveResume(saved, {config: {...identity.config, validity_policy: 'strict'}}, [job]), /identity/);
    game.choice_rejections.push({message: 'invalid target'}); game.record_hash = recordHash(game);
    assert.throws(() => validateLiveResume(saved, identity, [job]), /invalid game retained/);
});
