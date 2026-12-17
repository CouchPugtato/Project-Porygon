'use strict';

const {Resident}=require('./resident');
const {Field,decide}=require('./defense');
const {describe}=require('./correction_features');
const {select}=require('./correction_model');
const {executable}=require('./correction_data');
const {verified}=require('./native');
const {hashFile}=require('../tools/tactical_teacher_smoke');
const {digest}=require('../tools/entity_trial');

async function identity() {
    return digest(await Promise.all([__filename,executable,require.resolve('./correction_features'),
        require.resolve('./correction_model')].map(hashFile)));
}

class Corrected extends Resident {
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
            const input=describe(board,request,msg);
            let index=-1;
            if (input) {
                stats.searched++;
                const choice=select(this.net,input.rows.map(row=>row.x),input.gate,this.gated);
                index=input.rows[choice].index;
                if (index>=0) stats.corrected++;
            }
            if (this.search) {
                const proposal=index<0?msg:{...msg,...msg.options[index]};
                const result=decide(board,request,proposal,this.data,'defense');
                if (result?.index>=0) index=result.index;
            }
            if (index<0 || msg.options[index].command===msg.command) return msg;
            stats.changed++;
            if (msg.options[index].command.includes('switch')) stats.switches++;
            this.send(['pick',slot,msg.request_id,index].join(' '));
            return {...msg,...msg.options[index]};
        }};
    }
}

async function startCorrection(profile,i,data) {
    const {file,sha256,implementation,gated}=profile.correction;
    if (await hashFile(file)!==sha256 || implementation!==await identity()) throw Error('changed correction network');
    const {model}=await verified(file);
    const worker=new Corrected(profile.models[i],1,'cpu',null,{executable,mixInference:true});
    await worker.receive(-1,'ready');
    worker.send('residual');
    Object.assign(worker,{net:model,data,gated,search:profile.mode==='combined'});
    return worker;
}
module.exports={identity,startCorrection,Corrected};
