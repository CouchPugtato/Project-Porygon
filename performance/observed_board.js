'use strict';

const {Battle,Dex}=require('../external/pokemon-showdown/dist/sim');
const {FORMAT,capturePosition}=require('../tools/position_simulator');
const {verifiedView}=require('./live_worlds');

class Unsupported extends Error {}
const key=s=>s.replace(/^(p[12])[ab]: /,'$1: ');
const effect=s=>Dex.toID(s.replace(/^(move|ability): /,''));
const screens={reflect:5,lightscreen:5,auroraveil:5,tailwind:4,safeguard:5,mist:5,
    stealthrock:0,stickyweb:0,spikes:0,toxicspikes:0};
const rooms=new Set(['trickroom','gravity','magicroom','wonderroom']);
const weather=new Set(['sunnyday','raindance','snowscape','sandstorm']);

function hpFor(display,max,rng) {
    const percent=Number(display.split('/')[0]);
    if (!percent) return 0;
    if (percent===100) return max;
    const lo=Math.floor((percent-1)*max/100)+1;
    const hi=percent===99?max-1:Math.floor(percent*max/100);
    if (hi<lo) throw new Unsupported('hp outside displayed interval');
    return rng.random(lo,hi+1);
}

function splitLog(view) {
    const result=[];
    for (const line of view.log) {
        const p=line.split('|');
        if (p[1]==='-sethp' && p[4]?.startsWith('p')) throw new Unsupported('multiple private health displays');
        const index=['switch','drag','replace'].includes(p[1])?4:['-damage','-heal','-sethp'].includes(p[1])?3:0;
        if (index && p[2].startsWith(view.side) && p[index]?.includes('/')) {
            const [value,status]=p[index].split(' ');
            const [hp,max]=value.split('/').map(Number);
            p[index]=(hp===max?100:Math.min(99,Math.ceil(100*hp/max)))+'/100'+(status?' '+status:'');
            result.push('|split|'+view.side,line,p.join('|'));
        } else result.push(line);
    }
    return result;
}

function evidence(view) {
    const mons=new Map(),conditions=new Map(),damage=[];
    let turn=0,move=null;
    for (const line of view.log) {
        const [,event,who='',detail='',value='',...extra]=line.split('|');
        if (event==='turn') {turn=Number(who);move=null;}
        if (event==='-weather' && !detail.includes('upkeep')) {
            conditions.delete('weather');
            if (who!=='none') conditions.set('weather',{id:effect(who),turn});
        }
        if (event==='-fieldstart'||event==='-fieldend') {
            const id=effect(who),name=id.endsWith('terrain')?'terrain':id;
            if (event==='-fieldend') conditions.delete(name);
            else conditions.set(name,{id,turn});
        }
        if (event==='-sidestart'||event==='-sideend') {
            const side=who.slice(0,2),id=effect(detail),name=side+id;
            if (event==='-sideend') conditions.delete(name);
            else conditions.set(name,{id,turn,side,layers:1+(conditions.get(name)?.layers??0)});
        }
        if (event==='-swapsideconditions') throw new Unsupported('court change');
        if (event==='-clearallboost') for (const m of mons.values()) m.boosts={};
        if (!/^p[12][ab]?: /.test(who)) continue;
        const name=key(who);
        if (event==='switch'||event==='drag') {
            mons.set(name,{entry:turn,boosts:{},volatile:new Map(),uses:mons.get(name)?.uses??{},actions:0,chain:0});
            move=null;
        }
        const m=mons.get(name);
        if (!m) continue;
        if ((event==='detailschange' || event==='-formechange') && who.startsWith(view.side)) {
            m.form=Dex.toID(detail.split(',')[0]);
            continue;
        }
        if (event==='-transform') m.transformed=true;
        if (['replace','-formechange','detailschange','swap','-copyboost','-swapboost'].includes(event))
            throw new Unsupported('changed identity or boosts');
        if (event==='move') {
            const id=Dex.toID(detail);
            move={name,id};
            m.actions++;
            m.uses[id]=(m.uses[id]??0)+1;
            m.chain=Dex.moves.get(id).stallingMove?(m.lastTurn===turn-1?m.chain+1:1):0;
            m.last=id;
            m.lastTurn=turn;
        }
        if (event==='-fail') m.chain=0;
        if (event==='-activate' && value==='[fromitem]') m.booster=effect(detail);
        if (event==='-start') {
            let id=effect(detail);
            const boosted=/^(quarkdrive|protosynthesis)(atk|def|spa|spd|spe)$/.exec(id);
            if (boosted) {
                id=boosted[1];
                m.stat=boosted[2];
            }
            if (id==='encore') m.encore=m.last;
            if (id==='disable') m.disabled=Dex.toID(value);
            if (id==='healblock') m.healTurns=move?.id==='psychicnoise'?2:5;
            m.volatile.set(id,turn);
        }
        if (event==='-end') m.volatile.delete(effect(detail));
        if (event==='-boost'||event==='-unboost'||event==='-setboost') {
            const old=event==='-setboost'?0:m.boosts[detail]??0;
            m.boosts[detail]=Math.max(-6,Math.min(6,old+(event==='-unboost'?-1:1)*Number(value)));
        }
        if (event==='-clearboost') m.boosts={};
        if (event==='-clearnegativeboost'||event==='-clearpositiveboost')
            for (const k in m.boosts) if ((m.boosts[k]<0)===(event==='-clearnegativeboost')) m.boosts[k]=0;
        if (event==='-invertboost') for (const k in m.boosts) m.boosts[k]*=-1;
        const health=['switch','drag'].includes(event)?value:['-damage','-heal','-sethp'].includes(event)?detail:null;
        if (health) {
            const [hp,max]=health.split(' ')[0].split('/').map(Number);
            const ratio=hp?hp/max:0;
            if (event==='-damage' && move && move.name[1]!==name[1] && ratio>0 && m.hp>ratio &&
                ![value,...extra].some(s=>s.startsWith('[from]')))
                damage.push({...move,target:name,fraction:m.hp-ratio});
            m.hp=ratio;
        }
    }
    return {mons,conditions,damage};
}

function ownSet(p) {
    const [species,...parts]=p.details.split(', ');
    return {species,name:p.ident.slice(4),level:Number(parts.find(x=>/^L\d+$/.test(x))?.slice(1)??100),
        gender:parts.find(x=>x==='M'||x==='F')??'',moves:p.moves.slice(),ability:p.baseAbility,
        item:p.item,teraType:p.teraType,pokeball:p.pokeball,shiny:parts.includes('shiny')};
}

function conditions(battle,info) {
    const field=battle.field;
    for (const [name,{id,turn,side,layers}] of info.conditions) {
        const duration=side?screens[id]:5;
        if (side && !Object.hasOwn(screens,id) || !side && !rooms.has(id) && !id.endsWith('terrain') && !weather.has(id))
            throw new Unsupported('unsupported field effect');
        const state=battle.initEffectState({id,target:side?battle.getSide(side):field});
        if (duration) state.duration=Math.max(1,duration-(battle.turn-turn));
        if (side) {
            if (id==='spikes'||id==='toxicspikes') state.layers=layers;
            battle.getSide(side).sideConditions[id]=state;
        } else if (name==='weather'||name==='terrain') {
            field[name]=id;
            field[name+'State']=state;
        } else field.pseudoWeather[id]=state;
    }
}

function hydrate(battle,mon,own,observed,entry,rng) {
    const active=mon.position<2;
    mon.isActive=mon.isStarted=active;
    mon.newlySwitched=false;
    if (active) mon.side.active[mon.position]=mon;
    if (own) {
        const [hp,max]=own.condition.split(' ')[0].split('/').map(Number);
        if (hp) mon.maxhp=mon.baseMaxhp=mon.baseStoredStats.hp=max;
        mon.hp=hp;
        mon.status=own.condition.split(' ')[1]??'';
        Object.assign(mon.storedStats,own.stats);
        Object.assign(mon.baseStoredStats,own.stats);
        mon.ability=own.ability;
        mon.abilityState=battle.initEffectState({id:mon.ability,target:mon});
        if (own.terastallized) mon.terastallized=own.terastallized;
    } else if (observed) {
        if (!observed.health) throw new Unsupported('missing health');
        mon.hp=hpFor(observed.health.display,mon.maxhp,rng);
        mon.status=observed.status??'';
        if (observed.tera_type) mon.terastallized=Dex.types.get(observed.tera_type).name;
        if (observed.item?.current==='') {
            mon.item='';
            mon.itemState=battle.initEffectState({id:'',target:mon});
        }
    }
    if (!mon.hp) {
        if (active) throw new Unsupported('empty active slot');
        mon.fainted=true;
        mon.status='fnt';
    }
    mon.statusState=battle.initEffectState({id:mon.status,target:mon});
    if (mon.status==='slp') mon.statusState.time=mon.statusState.startTime=rng.random(1,4);
    if (mon.status==='tox') mon.statusState.stage=0;
    if (entry) for (const slot of mon.moveSlots) slot.pp=Math.max(0,slot.pp-(entry.uses[slot.id]??0));
    if (mon.terastallized) mon.apparentType=mon.terastallized;
    if (!active) return;
    if (!entry) throw new Unsupported('missing active identity');
    if (entry.transformed || entry.form && entry.form!==mon.species.id) throw new Unsupported('unresolved active form');
    mon.activeTurns=Math.max(1,battle.turn-entry.entry);
    Object.assign(mon.boosts,entry.boosts);
    if (entry.last) {
        mon.lastMove=battle.dex.getActiveMove(entry.last);
        mon.activeMoveActions=entry.actions;
    }
    if (entry.chain && entry.lastTurn===battle.turn-1)
        mon.volatiles.stall=battle.initEffectState({id:'stall',target:mon,counter:3**Math.min(entry.chain,6),duration:1});
    for (const [id,start] of entry.volatile) {
        if (id==='slowstart') {
            if (mon.ability!==id) throw new Unsupported('inconsistent slow start');
            mon.abilityState.counter=Math.max(1,5-(battle.turn-start-1));
            continue;
        }
        if (id==='protosynthesis'||id==='quarkdrive') {
            if (mon.ability!==id || !entry.stat) throw new Unsupported('inconsistent stat boost');
            mon.volatiles[id]=battle.initEffectState({id,target:mon,bestStat:entry.stat,fromBooster:entry.booster===id});
            continue;
        }
        const duration={taunt:3,yawn:2,encore:3,disable:5,healblock:entry.healTurns,throatchop:2};
        if (!Object.hasOwn(duration,id) && !['confusion','flashfire','charge','focusenergy','aquaring','ingrain'].includes(id))
            throw new Unsupported('unsupported volatile '+id);
        const state=battle.initEffectState({id,target:mon});
        if (id==='confusion') state.time=rng.random(1,5);
        if (duration[id]) state.duration=Math.max(1,duration[id]-battle.turn+start);
        if (id==='disable'||id==='encore') {
            state.move=id==='disable'?entry.disabled:entry.encore;
            if (!mon.moves.includes(state.move)) throw new Unsupported('missing affected move');
        }
        mon.volatiles[id]=state;
    }
}

function construct(view,facts,info,sets,rng) {
    const foe=facts.opponent;
    const known=new Map(foe.pokemon.map(p=>[p.key,p]));
    const order=[foe.active.a,foe.active.b,...sets.map(s=>s.key).filter(k=>!Object.values(foe.active).includes(k))];
    const roster=new Map(sets.map(s=>[s.key,s.set]));
    if (order.length!==6 || new Set(order).size!==6 || order.some(k=>!roster.has(k))) throw new Unsupported('roster order');
    const battle=new Battle({formatid:FORMAT,seed:Array.from({length:4},()=>rng.random(65536)).join(','),strictChoices:true});
    try {
        // no opening switch effects on a position already in progress
        battle.started=true;
        battle.turn=view.turn;
        const own=view.request.side.pokemon;
        battle.setPlayer(view.side,{name:view.request.side.name,team:own.map(ownSet)});
        battle.setPlayer(foe.side,{name:'Opponent',team:order.map(k=>({...structuredClone(roster.get(k)),name:k.slice(4)}))});
        for (const side of battle.sides) {
            side.foe=battle.sides[1-side.n];
            for (const [i,mon] of side.pokemon.entries()) {
                const p=side.id===view.side?own[i]:null;
                const id=p?p.ident:order[i];
                hydrate(battle,mon,p,p?null:known.get(id),info.mons.get(id),rng);
            }
            side.pokemonLeft=side.pokemon.filter(m=>m.hp).length;
            side.totalFainted=6-side.pokemonLeft;
            if (side.pokemon.some(m=>m.terastallized)) for (const m of side.pokemon) m.canTerastallize=null;
            side.clearChoice();
        }
        conditions(battle,info);
        battle.requestState='move';
        const me=battle.getSide(view.side);
        for (const [i,p] of me.active.entries()) {
            const req=view.request.active[i];
            if (req.moves.length!==p.moveSlots.length) throw new Unsupported('locked moves');
            for (const [j,m] of req.moves.entries()) {
                if (p.moveSlots[j].id!==m.id || !Number.isInteger(m.pp)) throw new Unsupported('changed move');
                p.moveSlots[j].pp=m.pp;
                p.moveSlots[j].disabled=m.disabled;
            }
            p.trapped=!!req.trapped;
            p.maybeTrapped=!!req.maybeTrapped;
        }
        for (const p of me.foe.active) {
            battle.runEvent('DisableMove',p);
            battle.runEvent('TrapPokemon',p);
            battle.runEvent('MaybeTrapPokemon',p);
        }
        battle.log=splitLog(view);
        const requests=battle.getRequests('move');
        for (const side of battle.sides) side.activeRequest=side===me?structuredClone(view.request):requests[side.n];
        for (const [i,p] of me.pokemon.entries()) {
            if (p.getHealth().secret!==own[i].condition || p.fullname!==own[i].ident)
                throw new Unsupported('inconsistent own roster');
        }
        const position=capturePosition(battle,'belief-sample');
        if (!verifiedView(position,view)) throw new Unsupported('projection mismatch');
        return position;
    } finally {battle.destroy();}
}
module.exports={Unsupported,hpFor,splitLog,evidence,construct};

