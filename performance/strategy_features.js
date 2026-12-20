'use strict';

const {Dex}=require('../external/pokemon-showdown/dist/sim');
const {Evidence,estimate}=require('./forecast');
const {features}=require('./position');
const {reserve,speed,hit}=require('./defense');

const effects={tailwind:4,reflect:5,lightscreen:5,auroraveil:5,trickroom:5,
    grassyterrain:5,electricterrain:5,psychicterrain:5,mistyterrain:5,
    sunnyday:5,raindance:5,sandstorm:5,snowscape:5};

class StrategyBoard extends Evidence {
    constructor() {
        super();
        this.starts=new Map();
    }
    event(line) {
        super.event(line);
        const [,kind,who='',detail='']=line.split('|');
        const side=kind.startsWith('-side')?who.slice(0,2):'';
        const id=Dex.toID((side?detail:who).replace(/^move: /,''));
        if (kind==='-weather' && detail!=='[upkeep]') {
            for (const name of ['sunnyday','raindance','sandstorm','snowscape']) this.starts.delete(name);
            if (id!=='none') this.starts.set(id,this.turn);
        }
        if (kind==='-sidestart'||kind==='-fieldstart') {
            if (id.endsWith('terrain')) for (const key of this.starts.keys())
                if (key.endsWith('terrain')) this.starts.delete(key);
            this.starts.set(side+id,this.turn);
        }
        if (kind==='-sideend'||kind==='-fieldend') this.starts.delete(side+id);
        if (kind==='-swapsideconditions') {
            for (const k of ['tailwind','reflect','lightscreen','auroraveil']) {
                const a=this.starts.get('p1'+k),b=this.starts.get('p2'+k);
                for (const [s,t] of [['p1',b],['p2',a]]) {
                    if (t===undefined) {this.starts.delete(s+k);this.sides[s].screens?.delete(k);}
                    else {this.starts.set(s+k,t);(this.sides[s].screens??=new Set()).add(k);}
                }
            }
        }
    }
    remaining(id,side='') {
        const start=this.starts.get(side+id);
        if (start===undefined) return 0;
        // extensions from hidden items unknown until public expiration
        return Math.max(1,effects[id]-this.turn+Math.max(1,start))/effects[id];
    }
}

const sum=xs=>xs.reduce((a,b)=>a+b,0);
const max=xs=>Math.max(0,...xs);
const guards=new Set(['protect','detect','spikyshield','silktrap','banefulbunker','kingsshield']);
const support=new Set(['helpinghand','followme','ragepowder','wideguard','quickguard','tailwind','trickroom']);

function attacks(mon,hidden) {
    const moves=mon.moves.map(id=>Dex.moves.get(id)).filter(m=>m.basePower);
    // neutral power estimates for unrevealed same type attacks
    if (hidden && mon.moves.length<4) for (const type of mon.types)
        moves.push({type,category:mon.stats.atk>mon.stats.spa?'Physical':'Special',priority:0,basePower:80});
    return moves;
}

function threats(board,users,targets,us,them,hidden) {
    const room=board.effects.has('trickroom');
    return users.map(user=>{
        const moves=attacks(user,hidden);
        return targets.map(target=>{
            let best=0,first=0,priority=0,spread=0;
            const faster=room?speed(user,us)<speed(target,them):speed(user,us)>speed(target,them);
            for (const move of moves) {
                const accuracy=typeof move.accuracy==='number'?move.accuracy/100:1;
                const amount=0.925*estimate(board,user,target,move,them,targets.length)*accuracy;
                best=Math.max(best,amount);
                if (move.priority>0) priority=Math.max(priority,amount);
                if (move.priority>0 || !move.priority && faster) first=Math.max(first,amount);
                if (['allAdjacent','allAdjacentFoes'].includes(move.target)) spread=Math.max(spread,amount);
            }
            return {best,first,priority,spread,faster};
        });
    });
}

function pressure(matrix,targets) {
    const result=[];
    for (const k of ['best','first','priority','spread']) {
        const amounts=targets.map((t,j)=>max(matrix.map(row=>row[j][k])));
        result.push(sum(amounts.map((a,j)=>Math.min(a,targets[j].hp))),sum(amounts.map((a,j)=>Number(a>=targets[j].hp))));
    }
    const focus=targets.filter((t,j)=>matrix.length===2 && matrix.every(r=>r[j].best<t.hp) &&
        sum(matrix.map(r=>r[j].best))>=t.hp);
    result.push(focus.length,sum(matrix.flat().map(a=>Number(a.faster)))/4);
    return result;
}

function strategic(board,request) {
    const teams=board.view(request);
    const x=features(teams);
    const [us,them]=teams;
    const own=request.side.pokemon;
    const active=us.active.map((m,i)=>({...m,item:own[i].item,ability:own[i].ability,
        moves:(request.active[i]?.moves??[]).filter(a=>!a.disabled).map(a=>a.id)})).filter(m=>m.hp>0);
    const foes=them.active.filter(m=>m?.hp>0);
    const bench=own.filter(p=>!p.active && !p.condition.startsWith('0 ')).map(reserve).filter(m=>m.hp>0);
    const out=threats(board,active,foes,us,them,false);
    const incoming=threats(board,foes,active,them,us,true);
    x.push(...pressure(out,foes),...pressure(incoming,active));
    for (const m of [active,foes]) {
        const has=set=>m.filter(p=>p.moves.some(id=>set.has(Dex.toID(id)))).length;
        x.push(has(guards),has(support),sum(m.map(p=>Number(p.status==='slp'||p.status==='frz'))),
            sum(m.map(p=>Math.max(p.boosts.atk??0,p.boosts.spa??0))),sum(m.map(p=>p.boosts.spe??0)));
    }
    const id=request.side.id;
    for (const k of Object.keys(effects)) {
        if (['tailwind','reflect','lightscreen','auroraveil'].includes(k))
            x.push(board.remaining(k,id),board.remaining(k,id==='p1'?'p2':'p1'));
        else x.push(board.remaining(k));
    }
    const into=threats(board,foes,bench,them,us,true);
    const from=threats(board,bench,foes,us,them,false);
    const safety=bench.map((m,i)=>m.hp-max(into.map(r=>r[i].best)));
    x.push(max(safety),safety.filter(v=>v>0.35).length/4,max(from.flat().map(a=>Math.min(1,a.best))),
        bench.length/4,sum(bench.map(p=>p.hp))/4,Math.min(board.turn,30)/30);
    const defensive=[],offensive=[];
    for (const [i,slot] of request.active.entries()) {
        if (!slot?.canTerastallize || !own[i].teraType || !us.active[i]?.hp) continue;
        const p=active.find(a=>a.stats===own[i].stats);
        if (!p) continue;
        const tera={...p,types:[own[i].teraType]};
        const before=max(incoming.map(r=>r[active.indexOf(p)].best));
        const after=max(threats(board,foes,[tera],them,us,true).map(r=>r[0].best));
        defensive.push(Math.min(p.hp,before)-Math.min(p.hp,after));
        for (const move of attacks(p,false)) if (move.type===own[i].teraType)
            offensive.push(max(foes.map(t=>hit(board,p,t,move,them)*(p.types.includes(move.type)?1/3:0.5))));
    }
    x.push(max(defensive),Math.min(1,max(offensive)));
    if (!x.every(Number.isFinite)) throw Error('nonfinite strategic features');
    return x;
}

function fromView(view) {
    const board=new StrategyBoard();
    for (const line of view.log) board.event(line);
    return strategic(board,view.request);
}
module.exports={StrategyBoard,strategic,fromView,pressure,threats};

