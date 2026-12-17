'use strict';

const {Resident}=require('./resident');
const {Field,decide}=require('./defense');
const {relations}=require('./relations');
const {inference}=require('./relation_model');
const {identity}=require('./relation_fit');
const {root,executable}=require('./relation_data');
const {verified}=require('./native');
const {hashFile}=require('../tools/tactical_teacher_smoke');

class Relational extends Resident {
    player(slot,...args) {
        const agent=super.player(slot,...args);
        const board=new Field();
        const stats=this.stats={searched:0,changed:0,corrected:0,switches:0};
        let request;
        return {...agent,send:msg=>{
            if (msg.type==='event') board.event(msg.line);
            if (msg.type==='request') request=msg.payload;
            agent.send(msg);
        },nextMessage:async type=>{
            const msg=await agent.nextMessage(type);
            if (type!=='action') return msg;
            const input=relations(board,request,msg);
            let index=-1;
            if (input) {
                stats.searched++;
                const {choice}=inference(this.net,input);
                index=input.candidates[choice].index;
                if (index>=0) stats.corrected++;
            }
            if (this.search) {
                const proposal=index<0?msg:{...msg,...msg.options[index]};
                const result=decide(board,request,proposal,this.data,'defense');
                if (result?.index>=0) index=result.index;
            }
            if (index<0||msg.options[index].command===msg.command) return msg;
            stats.changed++;
            if (msg.options[index].command.includes('switch')) stats.switches++;
            this.send(['pick',slot,msg.request_id,index].join(' '));
            return {...msg,...msg.options[index]};
        }};
    }
}

async function profile(models,name) {
    const file=root+'/'+name+'.json';
    const {version}=await verified(file);
    if (version!==await identity()) throw Error('changed model implementation');
    return {models,mode:'relations',relation:{file,sha:await hashFile(file),player:await hashFile(__filename)}};
}

async function startRelation(profile,i,data) {
    const {file,sha,player}=profile.relation;
    const {model,version}=await verified(file);
    if (sha!==await hashFile(file)||version!==await identity()||player!==await hashFile(__filename))
        throw Error('incompatible relation network');
    const worker=new Relational(profile.models[i],1,'cpu',null,{executable,mixInference:true});
    await worker.receive(-1,'ready');
    worker.send('relations');
    Object.assign(worker,{net:model,data,search:profile.mode==='combined'});
    return worker;
}

module.exports={Relational,profile,startRelation};
