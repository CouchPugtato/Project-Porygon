'use strict';

const {Dex}=require('../external/pokemon-showdown/dist/sim');

function health(condition) {
    const [hp,max]=condition.split(' ')[0].split('/').map(Number);
    return hp?hp/max:0;
}

function pokemon(details) {
    const species=Dex.species.get(details.split(',')[0]);
    const level=Number(details.match(/, L(\d+)/)?.[1]??100);
    const stats={};
    for (const [stat,base] of Object.entries(species.baseStats))
        stats[stat]=Math.floor((2*base+52)*level/100)+(stat==='hp'?level+10:5);
    return {types:species.types,level,stats,hp:1,moves:[],status:'',boosts:{}};
}

class Board {
    constructor() {
        this.turn=0;
        this.sides={};
        for (const id of ['p1','p2']) this.sides[id]={active:[],seen:new Map(),alive:6,hp:6,tera:1};
    }

    event(line) {
        const [,kind,name='',detail,condition]=line.split('|');
        if (kind==='turn') this.turn=Number(name);
        const team=this.sides[name.slice(0,2)];
        if (!team || !'ab'.includes(name[2])) return;
        const slot=Number(name[2]==='b');
        let mon=team.active[slot];
        if (kind==='switch'||kind==='drag'||kind==='replace') {
            const key=name.slice(5);
            mon=team.seen.get(key)??pokemon(detail);
            if (kind==='replace' && team.active[slot]) {
                team.hp+=1-team.active[slot].hp;
                team.active[slot].hp=1;
            }
            team.seen.set(key,mon);
            team.active[slot]=mon;
            mon.boosts={};
        }
        if (!mon) return;
        if (kind==='move' && !mon.moves.includes(detail)) mon.moves.push(detail);
        if (kind==='-terastallize') {team.tera=0;mon.types=[detail];}
        if (kind==='-status') mon.status=detail;
        if (kind==='-curestatus') mon.status='';
        if (kind==='-boost'||kind==='-unboost')
            mon.boosts[detail]=(mon.boosts[detail]??0)+(kind==='-boost'?1:-1)*Number(condition);
        if (kind==='faint') team.alive--;
        const changed=['switch','drag','replace'].includes(kind)?condition:
            ['-damage','-heal','-sethp'].includes(kind)?detail:null;
        if (changed) {
            const hp=health(changed);
            team.hp+=hp-mon.hp;
            mon.hp=hp;
            mon.status=changed.split(' ')[1]??'';
        }
    }

    view(request) {
        const id=request.side.id;
        const own=this.sides[id],foe=this.sides[id==='p1'?'p2':'p1'];
        const roster=request.side.pokemon;
        const active=own.active.map((mon,i)=>({...mon,...pokemon(roster[i].details),stats:roster[i].stats,
            types:roster[i].terastallized?[roster[i].terastallized]:Dex.species.get(roster[i].details.split(',')[0]).types,
            hp:health(roster[i].condition),max:parseInt(roster[i].condition.split('/')[1]),
            status:roster[i].condition.split(' ')[1]??'',boosts:mon.boosts}));
        return [{...own,active,hp:roster.reduce((n,m)=>n+health(m.condition),0),
            alive:roster.filter(m=>health(m.condition)>0).length},foe];
    }
}

function features([a,b]) {
    const side=t=>[t.alive/3,t.hp/3,...['hp','status','boost','speed'].map(k=>t.active.reduce((sum,m)=>{
        if (!m.hp) return sum;
        if (k==='hp') return sum+m.hp;
        if (k==='status') return sum+Number(Boolean(m.status));
        if (k==='boost') return sum+Object.values(m.boosts).reduce((x,y)=>x+y,0)/3;
        return sum+m.stats.spe/400;
    },0)),t.tera];
    const x=side(a),y=side(b);
    return [...x.map((v,i)=>v-y[i]),(a.alive+b.alive)/12,(a.hp+b.hp)/12,1];
}

module.exports={Board,features};
