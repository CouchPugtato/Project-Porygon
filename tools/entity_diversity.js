'use strict';

const path = require('node:path');
const {identity, digest, read} = require('./entity_trial');
const {curriculum} = require('./entity_curriculum');
const {hashFile} = require('./tactical_teacher_smoke');
const {writeJsonAtomic} = require('./counterfactual_rollout');
const {resume} = require('./entity_scale');
const {main, block} = require('./entity_continuation');

const base = path.resolve(__dirname, '../models/diagnostics');
const file = name => path.join(base, 'run_0471_entity_diversity_250k', name);
const source = name => path.join(base, 'run_0469_entity_100k', name);

// one shared milestone chosen before any confirmation games
function select(reports) {
    const ranked = reports.map(report => {
        const rows = report.development;
        if (rows.length !== 6 || rows.some(row => !(row.games > 0))) throw new Error('missing development games');
        const score = rows.reduce((total, row) => total + (row.wins + row.draws / 2) / row.games, 0) / rows.length;
        return {score, models: report.models, decisions: report.models[0].decisions};
    });
    return ranked.sort((a, b) => b.score - a.score || a.decisions - b.decisions)[0];
}

async function freeze() {
    const old = await read(source('plan.json'));
    const {hashes} = await identity();
    for (const name of ['entity_teams.js','entity_confirmation.js','entity_scale.js','entity_continuation.js',
        'entity_curriculum.js','entity_diversity.js']) hashes[name] = await hashFile(path.join(__dirname, name));
    for (const [key, hash] of Object.entries(old.hashes)) {
        if (!['entity_scale.js','entity_continuation.js'].includes(key) && hashes[key] !== hash)
            throw new Error('parent dependency changed ' + key);
    }
    const parent = block({...old, id: digest(old), file: source}, 3);
    const report = await resume(parent.file('report.json'), parent.id, {});
    if (!report.complete || report.models.map(m => m.seed).join() !== '46401,46402,46403')
        throw new Error('missing parent models');
    for (const m of report.models) {
        const state = await resume(parent.file(m.seed + '.json'), parent.id, {});
        if (m.decisions !== 100000 || state.consumed !== m.decisions || state.sha256 !== m.sha256 ||
            state.training.at(-1).update.updates !== m.updates || await hashFile(m.checkpoint) !== m.sha256)
            throw new Error('invalid parent ' + m.seed);
    }
    const plan = {...old, ...curriculum(), hashes, source_id: digest(old), parents: report.models,
        milestones: [100000,125000,150000,175000,200000,225000,250000],
        training: {opponent: 'paired random and tactical', seed_offset: 21000000},
        development: {random: 64, tactical: 64, seed: 31000000},
        confirmation: {random: 448, tactical: 224, seed: 32000000},
        scope: 'three fixed seeds on eight new teams of twelve unseen species',
        primary: 'final versus starting score against random with three points minimum gain and paired lower bound above zero',
        secondary: 'tactical transfer and best shared milestone by equal development opponent and seed weights with earlier ties',
        cap_seconds: 36000, stage_seconds: 7200, promotion: false};
    const saved = await read(file('plan.json'));
    if (saved && digest(plan) !== digest(saved)) throw new Error('diversity plan changed');
    if (!saved) await writeJsonAtomic(file('plan.json'), plan);
    return {...plan, id: digest(plan), file, select};
}

if (require.main === module) main(process.argv[2], {file, freeze}).catch(error => {
    console.error(error);
    process.exitCode = 1;
});
module.exports = {select, freeze};
