'use strict';

const {root}=require('./correction_data');
const {identity}=require('./correction_player');
const {trial}=require('./paired_trial');
const {models}=require('./search_data');
const {verified}=require('./native');
const {publish}=require('../tools/entity_trial');
const {hashFile}=require('../tools/tactical_teacher_smoke');

async function profile(parents,size,gated) {
    const file=root+'/model'+size+'.json';
    if ((await verified(file)).id!==(await verified(root+'/data.json')).id) throw Error('incompatible teacher data');
    return {models:parents,mode:'residual',correction:{file,sha256:await hashFile(file),implementation:await identity(),gated}};
}

function screen(report) {
    const results=[];
    for (const mode of ['gated','open']) {
        const small=report[mode+'2/tactical'],large=report[mode+'10/tactical'],random=report[mode+'10/random'];
        const extra=large.score-small.score;
        results.push({mode,extra,gain:large.gain,random:random.gain,advance:extra>=0.02 && large.gain>=0.03 && random.gain>=-0.04});
    }
    return results.sort((a,b)=>Number(b.advance)-Number(a.advance)||b.gain-a.gain);
}

function strongest(report) {
    const names=['gated2','gated10','open2','open10'];
    const stable=names.filter(name=>report[name+'/random'].gain>=-0.04);
    return (stable.length?stable:names).sort((a,b)=>report[b+'/tactical'].score-report[a+'/tactical'].score ||
        report[b+'/random'].score-report[a+'/random'].score)[0];
}

async function main(stage) {
    const parents=await models();
    const parent={models:parents,mode:'raw'};
    if (stage==='screen') {
        const profiles={parent};
        for (const mode of ['gated','open']) for (const size of [2,10])
            profiles[mode+size]=await profile(parents,size,mode==='gated');
        const report=await trial(512,profiles,[],48);
        const ranked=screen(report);
        const selected=ranked[0].advance?ranked[0].mode+'10':strongest(report);
        await publish(root+'/screen.json',{ranked,selected,profile:profiles[selected],report});
        console.log(ranked);
    } else if (stage==='confirm') {
        const selection=await verified(root+'/screen.json');
        const student=selection.ranked[0].advance?(await verified(root+'/scale.json')).profile:selection.profile;
        const profiles={parent,student,teacher:{models:parents,mode:'defense'},combined:{...student,mode:'combined'}};
        const report=await trial(515,profiles,[['student','parent'],['student','teacher'],['combined','teacher']],128);
        const improved=report['student/parent'].approximate95[0]>0.5 && report['student/tactical'].approximate95[0]>0 &&
            report['student/random'].gain>=-0.04;
        const strongerSearch=report['combined/teacher'].approximate95[0]>0.5 &&
            ['tactical','random'].every(k=>report['combined/'+k].score>=report['teacher/'+k].score-0.04);
        await publish(root+'/confirmation.json',{report,student,improved,strongerSearch});
        console.log({improved,strongerSearch});
    } else throw Error('expected screen or confirm');
}
if (require.main===module) main(process.argv[2]).catch(e=>{console.error(e);process.exitCode=1;});
module.exports={screen,profile,strongest};
