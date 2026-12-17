#include "battle_features.h"
#include "tactical_scoring.h"
#include <math.h>
#include <string.h>

// public base stats in species vocabulary order
typedef struct { const char *name; int hp, def, spd, spe; } Stats;
static const Stats stats[] = {
#include "public_stats.inc"
};

static const ObsPokemon *active(const ObsPokemon *team, int slot) {
    for (int i = 0; i < OBS_TEAM_SIZE; i++)
        if (team[i].active && team[i].active_slot == slot + 1 && !team[i].fainted)
            return team + i;
    return NULL;
}

static float stage(float n) {
    return n >= 0 ? (2 + n) / 2 : 2 / (2 - n);
}

// neutral level eighty estimate for the controlled team trials
static int neutral(int base) { return (2 * base + 31) * 4 / 5 + 5; }

static void matchup(float *x, const ParsedRequest *req, int slot, const ObsPokemon *user,
                    const ObsPokemon *foe, const MoveSemanticMetadata *move, int type, int multiple) {
    if (!foe || !user) return;
    x[TARGET_HP] = foe->hp_frac;
    TacticalAttackScore score;
    if (tactical_score_attack(move,type,user,foe,&score)) {
        x[TYPE_KNOWN] = 1;
        x[STAB] = score.stab_multiplier > 1;
        if (x[TERA] && req->active[slot].tera_type_id == type) {
            score.stab_multiplier = x[STAB] ? 2 : 1.5f;
            x[STAB] = 2 * (score.stab_multiplier - 1);
        }
        x[EFFECT] = score.type_multiplier / 4;
        x[IMMUNE] = score.type_multiplier == 0;
        x[RESISTED] = score.type_multiplier > 0 && score.type_multiplier < 1;
        x[SUPER] = score.type_multiplier > 1;
    }
    int id = foe->species_id, i = req->active_team_idx[slot];
    if (!foe->species_known_mode || id <= 0 || (size_t)id >= sizeof(stats) / sizeof(*stats) ||
        !stats[id].name || !req->active_team_idx_known[slot] || i < 0 || i >= OBS_TEAM_SIZE) return;
    const Stats *base = stats + id;
    const char *name = species_name_from_id(id);
    if (!name || strcmp(name,base->name)) return;
    float speed = req->side_stats_spe[i] * stage(user->boosts[4]);
    float other = neutral(base->spe) * stage(foe->boosts[4]);
    if (speed > 0) {
        x[SPEED_KNOWN] = 1;
        x[SPEED_EDGE] = (speed - other) / (speed + other);
    }
    int special = move->category == 3;
    float atk = (special ? req->side_stats_spa[i] : req->side_stats_atk[i]) * stage(user->boosts[special ? 2 : 0]);
    if (!x[TYPE_KNOWN] || atk <= 0) return;
    float def = neutral(special ? base->spd : base->def) * stage(foe->boosts[special ? 3 : 1]);
    float hp = base->hp == 1 ? 1 : neutral(base->hp) + 85;
    float damage = (34 * move->base_power * atk / def / 50 + 2) * score.stab_multiplier *
                   score.type_multiplier * 0.925f / hp;
    if (move->spread && multiple) damage *= 0.75f;
    x[DAMAGE_KNOWN] = 1;
    x[DAMAGE] = fminf(2,damage * score.hit_probability);
    x[KO] = foe->hp_frac > 0 && damage >= foe->hp_frac ? score.hit_probability : 0;
}

// worst visible stab type on either opponent
static void defensive(float *x, const Observation *obs, int index) {
    const ObsPokemon *bench = obs->self_team + index;
    x[SWITCH] = 1;
    x[USER_HP] = bench->hp_frac;
    MoveSemanticMetadata attack = {.category=2,.damaging=1,.accuracy=100,.base_power=1};
    for (int s = 0; s < 2; s++) {
        const ObsPokemon *foe = active(obs->opp_team,s);
        if (!foe) continue;
        for (int j = 0; j < 2; j++) {
            TacticalAttackScore score;
            if (!tactical_score_attack(&attack,j ? foe->type2_id : foe->type1_id,foe,bench,&score)) continue;
            x[SWITCH_KNOWN] = 1;
            x[SWITCH_PRESSURE] = fmaxf(x[SWITCH_PRESSURE],score.type_multiplier / 4);
        }
    }
}

static int target_row(int a, int j) { return 28 + ((a / 14) * 8 + a % 14) * 4 + j; }

static void describe(CandidateTape *t, const Decision *d, int a) {
    int s = a / 14, local = a % 14, k = local % 4;
    float *x = t->row[a].x;
    if (local >= 8) {
        defensive(x,&d->obs,local-8);
        return;
    }
    const ObsPokemon *user = active(d->obs.self_team,s);
    const ParsedRequest *req = &d->request;
    int id = req->active[s].move_id[k], type = move_type_from_id(id);
    MoveSemanticMetadata m = {0};
    move_semantics_from_id(id,&m);
    x[MOVE] = 1;
    x[USER_HP] = user ? user->hp_frac : 0;
    x[TERA] = local >= 4;
    x[POWER] = m.base_power / 150.f;
    x[HIT] = m.accuracy / 100.f;
    x[PHYSICAL] = m.category == 2;
    x[SPECIAL] = m.category == 3;
    x[STATUS] = m.category == 1;
    x[PRIORITY] = m.priority / 7.f;
    x[SPREAD] = m.spread;
    x[PROTECT] = m.protection;
    x[SUPPORT] = m.ally_support;
    x[SETUP] = m.setup;
    x[HEAL] = m.healing;
    x[RECOIL] = m.recoil;
    x[PIVOT] = m.self_switch;
    int mask = build_move_target_mask(req,s,k);
    const float *best = NULL;
    for (int j = 0; j < 4; j++) {
        if (mask ? !(mask & (1 << j)) : (!m.spread || j < 2)) continue;
        float *y = t->row[target_row(a,j)].x;
        memcpy(y,x,sizeof(float)*FEATURES);
        y[TARGET_ROW] = 1;
        y[FRIENDLY] = j < 2;
        const ObsPokemon *target = j < 2 ? active(d->obs.self_team,j ? 1-s : s) : active(d->obs.opp_team,j-2);
        if (!target) continue;
        matchup(y,req,s,user,target,&m,type,active(d->obs.opp_team,0) && active(d->obs.opp_team,1));
        if (j >= 2 && (!best || y[DAMAGE] > best[DAMAGE])) best = y;
    }
    if (best) memcpy(x+TARGET_HP,best+TARGET_HP,(TARGET_ROW-TARGET_HP)*sizeof(float));
}

void candidates_prepare(CandidateTape *t, const CandidateWeights *w, int nonlinear,
                        const float *hidden, const Decision *d) {
    prepare_actions(t,w,nonlinear?2:1,hidden,d);
}

void prepare_actions(CandidateTape *t, const CandidateWeights *w, int variant,
                     const float *hidden, const Decision *d) {
    int nonlinear = variant >= 2;
    memset(t,0,sizeof(*t));
    t->standalone = variant >= 3;
    t->mechanics = variant == 4;
    t->weights = w;
    t->nonlinear = nonlinear;
    for (int i = 0; i < 28; i++)
        if (d->obs.legal_mask[i]) {
            describe(t,d,i);
            if (t->mechanics) battle_features(t,d,i);
        }
    float state[ACTION_WIDTH] = {0};
    if (nonlinear) linear(hidden,*w->state,state,MEMORY,ACTION_WIDTH);
    for (int i = 0; i < ROWS; i++) {
        Candidate *c = t->row+i;
        if (!c->x[MOVE] && !c->x[SWITCH]) continue;
        for (int j = 0; j < FEATURES; j++) c->score += c->x[j] * w->direct[j];
        if (t->mechanics)
            for (int j=0;j<BATTLE_FEATURES;j++) c->score+=c->bonus[j]*((const BattleWeights *)w)->bonus[j];
        if (!nonlinear) continue;
        linear(c->x,*w->project,c->z,FEATURES,ACTION_WIDTH);
        for (int j = 0; j < ACTION_WIDTH; j++) {
            c->z[j] = tanhf(c->z[j]+state[j]);
            c->score += c->z[j] * w->score[j];
        }
    }
}

// the same interaction weights in either order
double candidate_score(const CandidateTape *t, int a, int b, int target) {
    if (target >= 0) a = target_row(a,target);
    double score = a >= 0 ? t->row[a].score : 0;
    if (target < 0 && b >= 0) score += t->row[b].score;
    if (a >= 0 && b >= 0 && t->nonlinear)
        for (int j = 0; j < ACTION_WIDTH; j++)
            score += t->weights->partner[j] * t->row[a].z[j] * t->row[b].z[j];
    if (t->mechanics && a>=0 && b>=0 && target<0)
        score+=cooperation(t->row+a,t->row+b,((const BattleWeights *)t->weights)->bonus,NULL,0);
    return score;
}

void candidate_gradient(const CandidateTape *t, CandidateGradient *g, int a, int b, int target, double delta) {
    if (target >= 0) a = target_row(a,target);
    if (a >= 0) g->score[a] += delta;
    if (target < 0 && b >= 0) g->score[b] += delta;
    if (a < 0 || b < 0 || !t->nonlinear) return;
    if (t->mechanics && target<0)
        cooperation(t->row+a,t->row+b,((const BattleWeights *)t->weights)->bonus,
                    ((BattleWeights *)g->weights)->bonus,delta);
    for (int j = 0; j < ACTION_WIDTH; j++) {
        g->weights->partner[j] += delta * t->row[a].z[j] * t->row[b].z[j];
        g->z[a][j] += delta * t->weights->partner[j] * t->row[b].z[j];
        g->z[b][j] += delta * t->weights->partner[j] * t->row[a].z[j];
    }
}

void candidates_finish(const CandidateTape *t, CandidateGradient *g, const float *hidden, float *dh) {
    float ds[ACTION_WIDTH] = {0};
    CandidateWeights *dw = g->weights;
    for (int i = 0; i < ROWS; i++) {
        const Candidate *c = t->row+i;
        if (!c->x[MOVE] && !c->x[SWITCH]) continue;
        for (int k = 0; k < FEATURES; k++) dw->direct[k] += g->score[i] * c->x[k];
        if (t->mechanics)
            for (int k=0;k<BATTLE_FEATURES;k++) ((BattleWeights *)dw)->bonus[k]+=g->score[i]*c->bonus[k];
        if (!t->nonlinear) continue;
        for (int j = 0; j < ACTION_WIDTH; j++) {
            dw->score[j] += g->score[i] * c->z[j];
            float dz = (g->z[i][j] + g->score[i] * t->weights->score[j]) * (1 - c->z[j]*c->z[j]);
            ds[j] += dz;
            for (int k = 0; k < FEATURES; k++) dw->project[k][j] += c->x[k] * dz;
        }
    }
    if (t->nonlinear)
        linear_backward(hidden,*t->weights->state,ds,*dw->state,dh,MEMORY,ACTION_WIDTH);
}
