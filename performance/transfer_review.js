'use strict';

const {verified}=require('./native');
const {Resident}=require('./resident');
const {executable}=require('./forecast_player');
const {dir}=require('./soft_examples');
const {publish}=require('../tools/entity_trial');
const {hashFile}=require('../tools/tactical_teacher_smoke');
const {parallel,resources}=require('./scheduler');

async function replay(model,games,lane) {
    if (await hashFile(model.checkpoint)!==model.sha256) throw Error('changed model');
    const worker=new Resident(model,1,'cpu',null,{executable});
    const groups={};
    try {
        await worker.receive(-1,'ready');
        worker.send('defense');
        for (const game of games) {
            await lane.check();
            const player=worker.player(0,1234);
            await player.start();
            let action,request,n=0;
            for (const line of game.text.trim().split('\n')) {
                const msg=JSON.parse(line);
                if (msg.type==='decision_accepted') {
                    const label=game.labels[n++];
                    if (request.active) {
                        const key=label.changed?'override':'unchanged';
                        const r=groups[key]??={count:0,switch:0,teacherSwitch:0,probability:0,entropy:0,top:0,tail:0};
                        r.count++;
                        r.teacherSwitch+=Number(msg.command.includes('switch'));
                        r.top+=Number(action.options[0].command===msg.command);
                        let mass=0;
                        for (const o of action.options) {
                            const p=Math.exp(o.logp);
                            mass+=p;
                            if (o.command.includes('switch')) r.switch+=p;
                            if (o.command===msg.command) r.probability+=p;
                            r.entropy-=p*o.logp;
                        }
                        if (!(mass>0 && mass<=1.00001)) throw Error('invalid policy mass '+mass);
                        r.tail+=Math.max(0,1-mass);
                    }
                    // the resident advances from observations and checks its own pending command
                    // subsequent events always follow the recorded teacher trajectory
                    msg.command=action.command;
                    msg.action=action.action;
                    msg.action2=action.action2;
                }
                player.send(msg);
                if (msg.type==='request') {request=msg.payload;action=await player.nextMessage('action');}
                if (msg.type==='battle_end') await player.nextMessage('episode_complete');
            }
            if (n!==game.labels.length) throw Error('unaligned replay');
        }
    } finally {await worker.close();}
    return groups;
}

async function main() {
    const {profiles}=await verified('models/diagnostics/run_0505_paired/report.json');
    const games=[];
    for (let i=0;i<3;i++) games.push(...(await verified(dir+'/block_0_'+i+'.json')).games);
    const limits=await resources(require('./trial.json'));
    const summary={};
    for (const [name,{models}] of Object.entries(profiles)) {
        const groups=await parallel(models,2,limits,Date.now()+600000,(model,lane)=>replay(model,games,lane));
        const out=summary[name]={};
        for (const key of ['override','unchanged']) {
            const count=groups[0][key].count;
            const row=out[key]={count};
            for (const field of ['switch','teacherSwitch','probability','entropy','top','tail'])
                row[field]=groups.reduce((n,g)=>n+g[key][field],0)/(groups.length*count);
        }
        console.log(name,out);
    }
    await publish(dir+'/transfer.json',summary);
}
if (require.main===module) main().catch(e=>{console.error(e);process.exitCode=1;});
