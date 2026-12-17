'use strict';

const {root}=require('./relation_data');
const {profile}=require('./relation_player');
const {trial}=require('./paired_trial');
const {models}=require('./search_data');
const {verified}=require('./native');
const {publish}=require('../tools/entity_trial');

function assess(report,names) {
    const last=names.at(-1),prior=names.at(-2);
    const gain=report[last+'/tactical'].gain;
    const extra=report[last+'/tactical'].score-report[prior+'/tactical'].score;
    const stable=name=>report[name+'/random'].gain>=-0.04;
    const candidates=Object.keys(report).filter(k=>k.endsWith('/tactical')).map(k=>k.split('/')[0])
        .filter(k=>!['parent','residual'].includes(k));
    const ranked=candidates.sort((a,b)=>Number(stable(b))-Number(stable(a))||
        report[b+'/tactical'].score-report[a+'/tactical'].score||report[b+'/random'].score-report[a+'/random'].score);
    const advance=stable(last)&&gain>=0.03&&extra>=0.02&&report[last+'/tactical'].score>report[names[0]+'/tactical'].score;
    return {gain,extra,advance,selected:ranked[0]};
}

function verdict(report) {
    const improved=report['student/parent'].approximate95[0]>0.5 &&
        report['student/tactical'].approximate95[0]>0 && report['student/random'].gain>=-0.04;
    const beatsResidual=report['student/residual'].approximate95[0]>0.5;
    const strongerSearch=report['combined/teacher'].approximate95[0]>0.5 &&
        ['random','tactical'].every(k=>report['combined/'+k].score>=report['teacher/'+k].score-0.04);
    return {improved,beatsResidual,strongerSearch};
}

async function main(stage) {
    const parents=await models();
    const parent={models:parents,mode:'raw'};
    const residual=(await verified('models/diagnostics/run_0511_corrections/screen.json')).profile;
    const profiles={parent,residual};
    if (stage==='confirm') {
        let selection=await verified(root+'/screen.json');
        for (const level of ['medium','large']) if (selection.advance) selection=await verified(root+'/'+level+'.json');
        const student=selection.profile;
        Object.assign(profiles,{student,teacher:{models:parents,mode:'defense'},combined:{...student,mode:'combined'}});
        const duels=[['student','parent'],['student','residual'],['student','teacher'],['combined','teacher']];
        // keep the original primary selection when an ablation ties both scores
        for (const name of ['full10','noaux10','plain10','mechanics10']) {
            if (name===selection.selected || !['random','tactical'].every(k=>
                selection.report[name+'/'+k].score===selection.report[selection.selected+'/'+k].score)) continue;
            profiles[name]=await profile(parents,name);
            duels.push([name,'student'],[name,'parent']);
        }
        const report=await trial(520,profiles,duels,128);
        const result=verdict(report);
        await publish(root+'/confirmation.json',{report,student,result,selected:selection.selected});
        console.log(result);
        return;
    }
    const id={screen:517,medium:518,large:519}[stage];
    if (!id) throw Error('unknown stage');
    const names=['full2','full5','full10'];
    const variants=['plain10','mechanics10','noaux10'];
    if (stage!=='screen') {
        const prior=await verified(root+'/'+(stage==='medium'?'screen':'medium')+'.json');
        if (!prior.advance) throw Error('scaling gate closed');
        names.push('full20');
        if (stage==='large') names.push('full43');
    }
    for (const name of [...names,...variants]) profiles[name]=await profile(parents,name);
    const report=await trial(id,profiles,[],48);
    const result=assess(report,names);
    await publish(root+'/'+stage+'.json',{...result,report,profile:profiles[result.selected]});
    console.log(result);
}
if (require.main===module) main(process.argv[2]??'screen').catch(e=>{console.error(e);process.exitCode=1;});
module.exports={assess,verdict};
