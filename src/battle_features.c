#include "battle_features.h"
#include "tactical_scoring.h"
#include <math.h>
#include <string.h>

// species stats from the public dex without set or team data
typedef struct { const char *name; int hp, def, spd, spe; } Species;
static const Species base[] = {
#include "public_stats.inc"
};

static int named(const char *value, const char *name) {
    return value && !strcmp(value,name);
}

static int has_type(const ObsPokemon *p, const char *name) {
    return (p->type1_known_mode && named(type_name_from_id(p->type1_id),name)) ||
           (p->type2_known_mode && named(type_name_from_id(p->type2_id),name));
}

static int ability(const ObsPokemon *p, const char *name) {
    return p->ability_known_mode == 2 && named(ability_name_from_id(p->ability_id),name);
}

static int item(const ObsPokemon *p, const char *name) {
    return p->item_known_mode == 2 && named(item_name_from_id(p->item_id),name);
}

static const ObsPokemon *at(const ObsPokemon *team, int slot) {
    for (int i=0;i<OBS_TEAM_SIZE;i++)
        if (team[i].active_slot==slot+1 && team[i].active && !team[i].fainted) return team+i;
    return NULL;
}

static float boost(float stage) {
    return stage>=0 ? 1+stage/2 : 2/(2-stage);
}

static float speed(const ObsPokemon *p, float stat, const ObsSide *side, int weather) {
    float value=stat*boost(p->boosts[4]);
    if (side->tailwind) value*=2;
    if (item(p,"choicescarf")) value*=1.5f;
    if (p->status_id==2 && !ability(p,"quickfeet")) value*=0.5f;
    if ((weather==1 && ability(p,"chlorophyll")) || (weather==2 && ability(p,"swiftswim")) ||
        (weather==3 && ability(p,"sandrush")) || (weather==4 && ability(p,"slushrush"))) value*=2;
    return value;
}

static int grounded(const ObsPokemon *p, const Observation *obs) {
    return obs->gravity || (!has_type(p,"flying") && !ability(p,"levitate") && !item(p,"airballoon"));
}

static float modifier(const Observation *obs, const ObsPokemon *actor, const ObsPokemon *target,
                      const MoveSemanticMetadata *m, int type, int friendly) {
    const char *name=type_name_from_id(type);
    const ObsSide *side=friendly?&obs->self_side:&obs->opp_side;
    int physical=m->category==2;
    float scale=1;
    if (side->aurora_veil || (physical?side->reflect:side->light_screen)) scale*=2.f/3;
    if (named(name,"fire") || named(name,"water")) {
        int fire=named(name,"fire");
        if (obs->weather_id==1) scale*=fire?1.5f:0.5f;
        if (obs->weather_id==2) scale*=fire?0.5f:1.5f;
    }
    if (obs->weather_id==3 && !physical && has_type(target,"rock")) scale/=1.5f;
    if (obs->weather_id==4 && physical && has_type(target,"ice")) scale/=1.5f;
    if (grounded(actor,obs) && ((obs->terrain_id==1 && named(name,"electric")) ||
        (obs->terrain_id==2 && named(name,"grass")) || (obs->terrain_id==4 && named(name,"psychic")))) scale*=1.3f;
    if (grounded(target,obs) && obs->terrain_id==3 && named(name,"dragon")) scale*=0.5f;
    if (physical && actor->status_id==1 && !ability(actor,"guts")) scale*=0.5f;
    if (physical && (ability(actor,"hugepower") || ability(actor,"purepower"))) scale*=2;
    if (item(actor,"lifeorb")) scale*=1.3f;
    if (item(actor,physical?"choiceband":"choicespecs")) scale*=1.5f;
    if ((named(name,"ground") && !grounded(target,obs)) ||
        (named(name,"water") && (ability(target,"waterabsorb") || ability(target,"stormdrain"))) ||
        (named(name,"electric") && (ability(target,"voltabsorb") || ability(target,"lightningrod"))) ||
        (named(name,"fire") && ability(target,"flashfire")) ||
        (named(name,"grass") && ability(target,"sapsipper"))) return 0;
    return scale;
}

// use revealed attacks when possible and visible stab types as a fallback
static float pressure(const Observation *obs, const ObsPokemon *target) {
    float worst=0;
    for (int s=0;s<2;s++) {
        const ObsPokemon *foe=at(obs->opp_team,s);
        if (!foe) continue;
        for (int k=0;k<6;k++) {
            MoveSemanticMetadata m={.base_power=80,.accuracy=100,.category=2,.damaging=1};
            int type=k?foe->type2_id:foe->type1_id;
            if (k>=2) {
                if (!foe->move_known[k-2] || !move_semantics_from_id(foe->move_id[k-2],&m)) continue;
                type=move_type_from_id(foe->move_id[k-2]);
            }
            TacticalAttackScore score;
            if (tactical_score_attack(&m,type,foe,target,&score))
                worst=fmaxf(worst,score.expected_power*modifier(obs,foe,target,&m,type,1)/480);
        }
    }
    return fminf(worst,2);
}

static int stat(int value,int level) {return (2*value+31)*level/100+5;}

static void target_features(Candidate *c,const Decision *d,const ObsPokemon *actor,const ObsPokemon *target,
                            int slot,int type,const MoveSemanticMetadata *m,int multiple) {
    float *x=c->x;
    const Observation *obs=&d->obs;
    const ParsedRequest *req=&d->request;
    int id=target->species_id, own=req->active_team_idx[slot];
    if (!target->species_known_mode || id<=0 || (size_t)id>=sizeof(base)/sizeof(*base) ||
        !base[id].name || !named(species_name_from_id(id),base[id].name) ||
        !req->active_team_idx_known[slot] || own<0 || own>=6 || !actor->level || !target->level) return;
    int level=target->level, special=m->category==3;
    const ObsSide *side=x[FRIENDLY]?&obs->self_side:&obs->opp_side;
    float mine=speed(actor,req->side_stats_spe[own],&obs->self_side,obs->weather_id);
    float other=speed(target,stat(base[id].spe,level),side,obs->weather_id);
    if (mine>0) {
        x[SPEED_EDGE]=(obs->trick_room?-1:1)*(mine-other)/(mine+other);
        c->bonus[ORDER]=m->priority? (m->priority>0?1:-1):x[SPEED_EDGE];
    }
    if (!x[DAMAGE_KNOWN]) return;
    float atk=(special?req->side_stats_spa[own]:req->side_stats_atk[own])*boost(actor->boosts[special?2:0]);
    int spdef=special!=obs->wonder_room;
    float def=stat(spdef?base[id].spd:base[id].def,level)*boost(target->boosts[spdef?3:1]);
    float hp=base[id].hp==1?1:stat(base[id].hp,level)+level+5;
    float damage=((2*actor->level/5+2)*m->base_power*atk/def/50+2)*x[EFFECT]*4*(1+0.5f*x[STAB]);
    damage*=modifier(obs,actor,target,m,type,x[FRIENDLY]);
    if (m->spread && multiple) damage*=0.75f;
    if (!x[FRIENDLY] && m->priority>0 && obs->terrain_id==4 && grounded(target,obs)) {
        c->bonus[PRIORITY_BLOCK]=1;
        damage=0;
    }
    float accuracy=fminf(1,x[HIT]*boost(actor->boosts[5])/boost(target->boosts[6]));
    int rolls=0;
    for (int r=85;r<=100;r++) rolls+=floorf(damage*r/100)>=ceilf(hp*target->hp_frac);
    if (target->hp_frac==1 && (ability(target,"sturdy") || item(target,"focussash"))) rolls=0;
    x[DAMAGE]=fminf(2,damage*accuracy*0.925f/hp);
    x[KO]=target->hp_frac>0?rolls*accuracy/16:0;
    c->bonus[KO_CHANCE]=x[KO];
    c->bonus[EARLY_KO]=x[KO]*c->bonus[ORDER];
}

void battle_features(CandidateTape *t,const Decision *d,int a) {
    int slot=a/14, local=a%14, k=local%4;
    Candidate *c=t->row+a;
    const Observation *obs=&d->obs;
    const ObsPokemon *user=at(obs->self_team,slot);
    if (local>=8) {
        for (int i=0;i<6;i++) {
            const ObsPokemon *p=obs->self_team+i;
            if (p->roster_slot!=local-7) continue;
            c->x[USER_HP]=p->hp_frac;
            c->x[SWITCH_PRESSURE]=pressure(obs,p);
            c->bonus[HEALTH_RISK]=c->x[SWITCH_PRESSURE]*(1-p->hp_frac);
            if (!item(p,"heavydutyboots")) c->bonus[SWITCH_COST]=obs->self_side.stealth_rock*0.125f+
                (grounded(p,obs)?obs->self_side.spikes/12.f:0);
        }
        return;
    }
    if (!user) return;
    int id=d->request.active[slot].move_id[k],type=move_type_from_id(id);
    MoveSemanticMetadata m={0};
    if (!move_semantics_from_id(id,&m)) return;
    const ObsPokemon *ally=at(obs->self_team,1-slot);
    int both=at(obs->opp_team,0) && at(obs->opp_team,1);
    int friendly=d->request.active[slot].move_target[k]==REQUEST_TARGET_ALL_ADJACENT;
    Candidate *best=NULL;
    for (int j=0;j<4;j++) {
        Candidate *y=t->row+28+(slot*8+local)*4+j;
        if (!y->x[TARGET_ROW]) continue;
        const ObsPokemon *target=j<2?(j?ally:user):at(obs->opp_team,j-2);
        if (!target) continue;
        target_features(y,d,user,target,slot,type,&m,both || (friendly && ally));
        if (j<2) continue;
        if (m.spread) c->bonus[SPREAD_DAMAGE]+=y->x[DAMAGE];
        if (!best || y->x[DAMAGE]>best->x[DAMAGE]) best=y;
    }
    if (best) {
        memcpy(c->x+TARGET_HP,best->x+TARGET_HP,(TARGET_ROW-TARGET_HP)*sizeof(float));
        memcpy(c->bonus,best->bonus,3*sizeof(float));
        c->bonus[PRIORITY_BLOCK]=best->bonus[PRIORITY_BLOCK];
    }
    TacticalAttackScore score;
    if (friendly && ally && tactical_score_attack(&m,type,user,ally,&score))
        c->bonus[FRIEND_HIT]=score.expected_power*modifier(obs,user,ally,&m,type,1)/200;
    float risk=pressure(obs,user);
    c->bonus[UNDER_PRESSURE]=m.protection*risk;
    c->bonus[REPEAT_PROTECT]=m.protection*fminf(1,user->protect_chain_count);
    c->bonus[FREE_SETUP]=m.setup*fmaxf(0,user->hp_frac-risk);
    if (c->x[TERA] && d->request.active[slot].tera_type_id>0) {
        ObsPokemon tera=*user;
        tera.type1_id=d->request.active[slot].tera_type_id;
        tera.type2_id=0;
        c->bonus[DEFENSIVE_TERA]=risk-pressure(obs,&tera);
    }
}

float cooperation(const Candidate *a,const Candidate *b,const float *weights,float *gradient,double delta) {
    float values[]={
        a->x[SUPPORT]*(b->x[PHYSICAL]+b->x[SPECIAL])+b->x[SUPPORT]*(a->x[PHYSICAL]+a->x[SPECIAL]),
        a->bonus[FRIEND_HIT]*b->x[PROTECT]+b->bonus[FRIEND_HIT]*a->x[PROTECT],
        a->x[PROTECT]*b->x[PROTECT]
    };
    float score=0;
    for (int i=0;i<3;i++) {
        score+=weights[SUPPORT_ATTACK+i]*values[i];
        if (gradient) gradient[SUPPORT_ATTACK+i]+=delta*values[i];
    }
    return score;
}
