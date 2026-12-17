'use strict';

const {Dex}=require('../external/pokemon-showdown/dist/sim');
const {Field,hit,speed}=require('./defense');
const {features}=require('./position');
const {predict}=require('./search_value');
const {inputs,forward}=require('./response_fit');

const support=new Set(['helpinghand','followme','ragepowder','tailwind','reflect','lightscreen','wideguard',
    'swordsdance','nastyplot','calmmind','bulkup','dragondance','recover','roost','slackoff']);
const spread=m=>m.target==='allAdjacent'||m.target==='allAdjacentFoes';
const slot=name=>Number(name[2]==='b');
const clamp=n=>Math.min(6,Math.max(-6,n));

class Evidence extends Field {
    constructor(net) {
        super();
        this.net=net;
        this.bias=Array(16).fill(0);
    }
    observe(request) {
        if (!request.active || !this.net) return;
        const view=this.view(request);
        if (!view.every(t=>t.active.length===2 && t.active.every(m=>m?.hp))) return;
        this.pending={id:request.side.id,p:forward(this.net,inputs(view)).p,labels:[]};
    }
    event(line) {
        super.event(line);
        const [,kind,name='',detail='',target='']=line.split('|');
        if (kind==='turn') this.pending=null;
        const m=this.sides[name.slice(0,2)]?.active[slot(name)];
        if (!m) return;
        if (kind==='-ability') m.ability=Dex.toID(detail);
        if (kind==='-item') m.item=Dex.toID(detail);
        if (kind==='-enditem') m.item='';
        if (kind==='-clearboost') m.boosts={};
        if (kind!=='move') return;
        m.recent=Dex.toID(detail);
        const pending=this.pending;
        if (!pending || name.startsWith(pending.id)) return;
        pending.labels[slot(name)]??=spread(Dex.moves.get(detail))?2:target.startsWith(pending.id)?slot(target):3;
        const [a,b]=pending.labels;
        if (a===undefined||b===undefined) return;
        for (let i=0;i<16;i++) this.bias[i]=0.8*this.bias[i]+Number(i===4*a+b)-pending.p[i];
        this.pending=null;
    }
}

function estimate(board,u,t,m,side,targets=2) {
    if (!m.basePower) return 0;
    const immunity={waterabsorb:'Water',stormdrain:'Water',dryskin:'Water',flashfire:'Fire',
        voltabsorb:'Electric',lightningrod:'Electric',motordrive:'Electric',sapsipper:'Grass',eartheater:'Ground'};
    if (immunity[t.ability]===m.type || (t.item==='airballoon' && m.type==='Ground') ||
        (t.ability==='soundproof' && m.flags?.sound)) return 0;
    let d=hit(board,u,t,m,side);
    if (spread(m) && targets<2) d/=0.75;
    if (t.hp===1 && ['multiscale','shadowshield'].includes(t.ability)) d*=0.5;
    if (t.ability==='thickfat' && ['Fire','Ice'].includes(m.type)) d*=0.5;
    if (m.category==='Physical') {
        if (u.item==='choiceband') d*=1.5;
        if (u.ability==='hugepower'||u.ability==='purepower') d*=2;
        if (u.ability==='guts' && u.status) d*=u.status==='brn'?3:1.5;
        if (board.weather==='Snow' && t.types.includes('Ice')) d/=1.5;
    } else {
        if (u.item==='choicespecs') d*=1.5;
        if (t.item==='assaultvest') d/=1.5;
        if (board.weather==='Sandstorm' && t.types.includes('Rock')) d/=1.5;
    }
    if (u.ability==='technician' && m.basePower<=60) d*=1.5;
    if (u.ability==='adaptability' && u.types.includes(m.type)) d*=4/3;
    if (m.multihit) d*=Array.isArray(m.multihit)?(u.ability==='skilllink'?m.multihit[1]:3):m.multihit;
    if (t.item==='eviolite') d/=1.5;
    return d;
}

function prepare(ctx,world,p,n) {
    const {view,board,best,amount}=ctx;
    const posterior=p.map((v,i)=>v*Math.exp(board.bias[i]));
    let r=world.draws[9][0]*posterior.reduce((a,b)=>a+b);
    const pair=posterior.findIndex(v=>(r-=v)<=0);
    for (let i=0;i<2;i++) {
        const m=view[1].active[i];
        const known=m.moves.map(id=>Dex.moves.get(id)).filter(x=>x.basePower);
        // favor observed attacks once the move history constrains the remaining slots
        if (known.length && world.draws[10+i][1]<m.moves.length/4) world.moves[i]=known;
        const aim=n%4===3?(i?pair%4:Math.floor(pair/4)):-1;
        world.response[i]=best(m,world.moves[i],view[0].active,aim,amount);
    }
    if (n>=4 && view.some(t=>t.alive<=3 || t.active.some(m=>m.hp<0.4))) world.depth=3;
}

function adjust(team,m,change) {
    if (!m.hp) return;
    const hp=Math.max(0,Math.min(1,m.hp+change));
    team.hp+=hp-m.hp;
    if (!hp) team.alive--;
    m.hp=hp;
}

function replace(team,i,reserve) {
    const m=team.active[i]={...reserve,boosts:{}};
    const hazards=team.screens;
    if (m.item!=='heavydutyboots' && m.ability!=='magicguard') {
        if (hazards.has('stealthrock')) adjust(team,m,-0.125*2**Dex.getEffectiveness('Rock',m.types));
        if (hazards.has('spikes') && !m.types.includes('Flying') && m.ability!=='levitate') adjust(team,m,-0.125);
    }
}

function assist(team,user,move) {
    const id=move.id;
    if (id==='helpinghand') team.help=true;
    else if (id==='followme'||id==='ragepowder') team.redirect=user;
    else if (id==='wideguard') team.guard=true;
    else if (move.heal) adjust(team,user,move.heal[0]/move.heal[1]);
    else if (move.boosts) for (const [stat,n] of Object.entries(move.boosts)) user.boosts[stat]=clamp((user.boosts[stat]??0)+n);
    else team.screens.add(id);
}

function simulate(ctx,row,world) {
    const {view,board,weights,continuation,best,amount}=ctx;
    const teams=view.map(t=>({...t,screens:new Set(t.screens),active:t.active.map(m=>({...m,boosts:{...m.boosts}}))}));
    const loss=[0,0];
    for (let turn=0;turn<world.depth;turn++) {
        const queue=[];
        for (const t of teams) {
            t.guard=t.help=false;
            t.redirect=null;
            for (const m of t.active) m.shield=false;
        }
        for (let side=0;side<2;side++) for (let i=0;i<2;i++) {
            const team=teams[side],u=team.active[i],other=teams[1-side];
            const a=turn?best(u,side?world.moves[i]:continuation.get(u.key),other.active,-1,amount):
                side?world.response[i]:row.actions[i];
            if (!a) continue;
            const [roll,accuracy,tie]=world.draws[4*turn+2*side+i];
            if (a.switch) {replace(team,i,a.switch);continue;}
            if (a.shield) {u.shield=accuracy<1/3**(u.last===board.turn-1?u.chain:0);continue;}
            const s=speed(u,team)*(side?0.88+0.24*tie:1);
            const priority=a.move.priority+(a.support&&u.ability==='prankster'?1:0);
            queue.push({side,i,u,a,roll,accuracy,order:priority*10000+(board.effects.has('trickroom')?-s:s)+tie/100});
        }
        queue.sort((a,b)=>b.order-a.order);
        for (const {side,i,u,a,roll,accuracy} of queue) {
            if (!u.hp || (u.status==='par' && roll<0.25) || (u.status==='slp' && !turn)) continue;
            const team=teams[side],other=teams[1-side],m=a.move;
            if (a.support) {assist(team,u,m);continue;}
            if (m.accuracy!==true && m.accuracy<100*accuracy) continue;
            const partner=team.active[1-i];
            const targets=spread(m)?other.active.filter(t=>t.hp):[other.redirect?.hp?other.redirect:
                other.active[a.j].hp?other.active[a.j]:other.active[1-a.j]];
            if (m.target==='allAdjacent' && partner.hp) targets.push(partner);
            let total=0;
            for (const t of targets) {
                const owner=t===partner?team:other;
                if (!t.hp || (t.shield&&!m.breaksProtect) || (spread(m)&&owner.guard)) continue;
                let d=estimate(board,u,t,m,owner,targets.length)*(85+Math.floor(16*roll))/100;
                if (team.help) d*=1.5;
                if (t.hp===1 && d>=1 && (t.ability==='sturdy'||t.item==='focussash')) {
                    d=1-1/(t.max||t.stats.hp);
                    if (t.item==='focussash') t.item='';
                }
                total+=Math.min(t.hp,d);
                adjust(owner,t,-d);
                if (t.item==='sitrusberry' && t.hp && t.hp<=0.5) {adjust(owner,t,0.25);t.item='';}
            }
            if (total && u.item==='lifeorb' && u.ability!=='magicguard') adjust(team,u,-0.1);
            if (total && m.drain) adjust(team,u,total*m.drain[0]/m.drain[1]);
            if (total && m.recoil) adjust(team,u,-total*m.recoil[0]/m.recoil[1]);
            if (total && m.self?.boosts) assist(team,u,m.self);
        }
        for (const t of teams) for (const m of t.active) {
            if (m.ability!=='magicguard') {
                if (m.status==='brn') adjust(t,m,-1/16);
                if (m.status==='psn'||m.status==='tox') adjust(t,m,-1/8);
                if (board.weather==='Sandstorm' && !m.types.some(x=>['Ground','Rock','Steel'].includes(x))) adjust(t,m,-1/16);
            }
            if (m.item==='leftovers') adjust(t,m,1/16);
        }
        if (!turn) for (let i=0;i<2;i++) loss[i]=Number(!teams[0].active[i].hp);
        if (teams.some(t=>t.active.some(m=>!m.hp))) break;
    }
    const [a,b]=teams;
    const position=t=>['tailwind','reflect','lightscreen'].reduce((s,k)=>s+Number(t.screens.has(k)),0);
    const value=!a.alive?0:!b.alive?1:Math.max(0,Math.min(1,predict(weights,features(teams))+0.02*(position(a)-position(b))));
    return {value,loss};
}

module.exports={Evidence,estimate,prepare,simulate,support,replace};
