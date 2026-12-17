'use strict';

const {verified}=require('./native');
const {models}=require('./search_data');
const {dir}=require('./soft_examples');
const {trial}=require('./paired_trial');
const {publish}=require('../tools/entity_trial');

function verdict(report) {
    const student=report['student/tactical'],direct=report['student/parent'];
    return {studentImproved:student.approximate95[0]>0 && direct.approximate95[0]>0.5 &&
        report['student/random'].gain>=-0.04,
        searchImproved:report['combined/teacher'].approximate95[0]>0.5 &&
            report['combined/random'].score>=report['teacher/random'].score-0.04 &&
            report['combined/tactical'].score>=report['teacher/tactical'].score-0.04};
}

async function main(stage) {
    const id={pilot:508,scale:509,large:510}[stage];
    if (!id) throw Error('invalid confirmation stage');
    const data=await verified(dir+'/'+stage+'_trend.json');
    const source=await verified(dir+'/'+stage+'.json');
    if (data.id!==source.id) throw Error('changed selection');
    const parents=await models();
    const profiles={parent:{models:parents,mode:'raw'},student:data.profile,
        teacher:{models:parents,mode:source.mode},combined:{models:data.profile.models,mode:source.mode}};
    const report=await trial(id,profiles,[['student','parent'],['student','teacher'],['combined','teacher']],64);
    const result=verdict(report);
    await publish(dir+'/'+stage+'_confirmation.json',{report,result,selected:data.selected});
    console.log(result);
}
if (require.main===module) main(process.argv[2]??'pilot').catch(e=>{console.error(e);process.exitCode=1;});
module.exports={verdict};
