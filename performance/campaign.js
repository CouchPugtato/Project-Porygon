'use strict';

const path = require('node:path');
const fs = require('node:fs/promises');
const {read, digest, publish} = require('../tools/entity_trial');
const {hashFile} = require('../tools/tactical_teacher_smoke');
const {resume} = require('../tools/entity_scale');
const {writeJsonAtomic} = require('../tools/counterfactual_rollout');
const {engine, checkpoints, freeze, locked, base, file: checkFile, source, choose} = require('./learning_check');
const {expand, shuffle} = require('./rosters');
const {train, evaluate, validate} = require('./run');
const {resources, parallel, profile} = require('./scheduler');

// rotate partners and opponents after every full pass through the roster
function pair(index) {
    const block = Math.floor(index / 2);
    const first = block % 64;
    const offset = 1 + Math.floor(block / 64) % 63;
    return [first, (first + offset) % 64];
}

function schedule(mix, history, seed) {
    const counts = [mix.tactical, mix.historical, 100 - mix.tactical - mix.historical];
    if (!history.length || !counts.every(n => Number.isInteger(n) && n >= 0 && n % 10 === 0))
        throw Error('invalid opponent mix');
    const names = ['tactical','historical','random'];
    const opponents = counts.flatMap((n,i) => Array(n / 10).fill(names[i]));
    return (index, worker) => {
        const block = Math.floor(index / 2);
        const cycle = Math.floor(block / 10);
        const opponent = shuffle(opponents, seed + 193 * cycle + worker)[block % 10];
        // keep each frozen opponent loaded across several cycles
        const model = history[(Math.floor(cycle / 5) + worker) % history.length];
        return opponent === 'historical' ? {opponent, model} : {opponent};
    };
}

async function prepare(file, settings) {
    const original = await read(source('plan.json'));
    const gate = await read(checkFile('plan.json'));
    if (!gate) throw Error('missing paired learning check');
    const hashes = await engine();
    const sameEngine = digest(gate.hashes) === digest(hashes);
    const corrections = await read(path.join(__dirname,'terminal_fix.json'));
    if (!sameEngine && (gate.hashes['resident.js'] !== corrections.before ||
        hashes['resident.js'] !== corrections.after ||
        digest({...gate.hashes,'resident.js':corrections.after}) !== digest(hashes)))
        throw Error('learning engine changed');
    const parents = await checkpoints(original, 250000);
    if (digest(parents) !== digest(gate.parents)) throw Error('parent mismatch');
    const result = await resume(checkFile('result.json'), digest(gate), {});
    if (!result.summary || result.batch !== choose(result.summary, gate.margin)) throw Error('incomplete paired learning check');
    const config = {...settings, batch:result.batch, tacticalPercent:0};
    validate(config);
    if (config.backend !== gate.config.backend || ![1,2].includes(config.batch) ||
        config.decisions !== 50000 || config.opponents.length !== 5 || config.confirmationGames !== 448 ||
        !Number.isInteger(config.campaignSeconds) || config.campaignSeconds > 43200 || config.campaignSeconds <= 0)
        throw Error('unexpected campaign settings');
    const history = [...original.parents, ...await checkpoints(original,225000), ...parents];
    for (const m of history) if (await hashFile(m.checkpoint) !== m.sha256) throw Error('changed opponent');
    for (const mix of config.opponents) schedule(mix,history,0);
    hashes.campaign = await hashFile(__filename);
    hashes.rosters = await hashFile(require.resolve('./rosters'));
    const pools = expand(original, config.opponents.length);
    const checked = await read(path.join(base,'run_0473_roster_check.json'));
    if (!checked || checked.checksum !== digest(checked.state) || pools.stages.some((teams,i) => {
        const check = checked.state.results[i];
        return !check || check.teams !== digest(teams) || check.games.length !== 128;
    })) throw Error('run the roster check before starting the campaign');
    const plan = {config, hashes, gate:digest(result), parents, history, ...pools,
        primary:'final versus 250k paired score against random on new species',
        secondary:'tactical transfer and equal weight development selection with earlier ties',
        promotion:false};
    const saved = await read(file('plan.json'));
    if (!saved || digest(saved) === digest(plan)) return freeze(file,plan);
    // preserve the original recovery keys and bind the protocol correction separately
    if (digest(saved) !== corrections.plan || digest({...saved,hashes:{...saved.hashes,
        'resident.js':corrections.after,campaign:hashes.campaign}}) !== digest(plan))
        throw Error('incompatible campaign revision');
    const revision = {source:digest(saved), plan:digest(plan), hashes, change:'ignore trailing simulator events after battle end'};
    const revisionFile = file('terminal_revision.json');
    const existing = await read(revisionFile);
    if (existing && digest(existing) !== digest(revision)) throw Error('campaign revision changed');
    if (!existing) await writeJsonAtomic(revisionFile,revision);
    return {...plan,file,id:digest(saved)};
}

function compareJobs(before, after) {
    return [...before.map(model => ({label:'initial',model})),...after.map(model => ({label:'trained',model}))];
}

function select(reports) {
    const score = r => ['random','tactical'].reduce((sum,k) => {
        const row = r.development[k].after;
        return sum + (row.wins + row.draws / 2) / row.games / 2;
    },0);
    return reports.reduce((best,row) => score(row) > score(best) ? row : best);
}

async function advance(plan, limits, deadline) {
    const {config,file} = plan;
    let parents = plan.parents;
    const reports = [];
    for (const [i,teams] of plan.stages.entries()) {
        const goal = 250000 + (i+1) * config.decisions;
        const name = file(goal + '_report.json');
        const history = [...plan.history, ...reports.flatMap(r => r.models)];
        const id = digest([plan.id,goal,parents,history]);
        const report = await resume(name,id,{});
        if (report.complete) {
            for (const m of report.models) {
                if (m.decisions !== goal || await hashFile(m.checkpoint) !== m.sha256) throw Error('changed stage snapshot');
            }
            reports.push(report);
            parents = report.models;
            continue;
        }
        const offset = config.trainingSeed + i * 5000000;
        const ctx = {id, file:n => file(goal + '_' + n), teams, config:{...config,trainingSeed:offset}, pair,
            schedule:schedule(config.opponents[i],history,offset)};
        const cursors = await Promise.all(parents.map(async m =>
            (await resume(ctx.file(m.seed + '.json'), digest([id,m.seed]), {batches:0})).batches));
        const start = performance.now();
        const states = await parallel(parents,config.seedWorkers,limits,deadline,(p,lane) => train(ctx,p,lane));
        report.slice = profile(states.flatMap((s,k) => s.rows.slice(cursors[k])), (performance.now()-start)/1000);
        report.models = states.map(s => s.model);
        report.opponents = {random:0, tactical:0, historical:0};
        for (const s of states) for (const row of s.rows)
            for (const [opponent] of row.outcomes) report.opponents[opponent]++;
        report.development = await evaluate({...ctx,teams:plan.evaluation},compareJobs(plan.parents,report.models),limits,deadline);
        report.complete = true;
        await publish(name,report);
        console.log('[campaign]',goal,'random',report.development.random.after.win_rate,
            'tactical',report.development.tactical.after.win_rate);
        return;
    }
    const best = select(reports);
    await publish(file('selection.json'), {id:plan.id,models:best.models});
    const ctx = {...plan,teams:plan.evaluation,split:'confirmation',file:n => file('final_' + n),
        config:{...config,gamesPerOpponent:config.confirmationGames,evaluationSeed:config.confirmationSeed}};
    const jobs = compareJobs(plan.parents,parents);
    // use the same side swaps for all milestones without another selection pass
    if (best !== reports.at(-1)) jobs.push(...best.models.map(model => ({label:'parent',model})));
    const scores = await evaluate(ctx,jobs,limits,deadline);
    const summary = {};
    for (const [opponent,row] of Object.entries(scores)) {
        const contrast = row.initial_vs_parent;
        summary[opponent] = {baseline:row.before, final:row.after, selected:row.parent ?? row.after,
            final_vs_baseline:{gain:row.paired_gain, interval:row.interval},
            selected_vs_baseline:contrast ? {gain:-contrast.gain,interval:contrast.interval &&
                {low:-contrast.interval.high,high:-contrast.interval.low}} : {gain:row.paired_gain,interval:row.interval}};
    }
    await publish(file('confirmation.json'), {id:plan.id,baseline:plan.parents[0].decisions,final:parents[0].decisions,
        selected:best.models[0].decisions,summary});
    console.log(JSON.stringify(summary));
}

async function main(mode) {
    if (!['prepare','next'].includes(mode)) throw Error('expected prepare or next');
    const settings = await read(path.join(__dirname,'campaign.json'));
    if (settings.run !== 'run_0473_entity_500k') throw Error('unexpected campaign directory');
    const file = name => path.join(base,settings.run,name);
    await locked(file,async () => {
        const plan = await prepare(file,settings);
        const budget = file('budget.json');
        const prior = (await read(budget))?.seconds ?? 0;
        const remaining = settings.campaignSeconds - prior;
        console.log('[campaign] batch',plan.config.batch,'remaining',Math.floor(remaining)+'s');
        if (mode === 'prepare') return;
        if (await read(file('confirmation.json'))) {
            console.log((await resume(file('confirmation.json'),plan.id,{})).summary);
            return;
        }
        const disk = await fs.statfs(base);
        if (disk.bavail * disk.bsize < 8 * 1024 ** 3) throw Error('less than 8 GiB free');
        const start = Date.now();
        const deadline = start + 1000 * Math.min(remaining,settings.seconds);
        if (deadline <= start) throw Error('campaign budget exhausted');
        let pending = Promise.resolve(), budgetError;
        const store = () => writeJsonAtomic(budget,{seconds:prior + (Date.now()-start)/1000});
        const timer = setInterval(() => {
            pending = pending.then(store).catch(error => {budgetError = error;});
            console.log('[campaign] elapsed', Math.round((Date.now()-start)/1000)+'s');
        },60000);
        try {
            await advance(plan,await resources(plan.config),deadline);
        } finally {
            clearInterval(timer);
            await pending;
            await store();
            if (budgetError) throw budgetError;
        }
    });
}

if (require.main === module) main(process.argv[2]).catch(e => {console.error(e);process.exitCode=1;});
module.exports = {pair,schedule,select,advance};
