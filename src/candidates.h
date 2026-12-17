#pragma once
#include "trial_policy.h"

enum Feature {
    MOVE, SWITCH, TERA, POWER, HIT, PHYSICAL, SPECIAL, STATUS, PRIORITY, SPREAD, PROTECT,
    SUPPORT, SETUP, HEAL, RECOIL, PIVOT, USER_HP, TARGET_HP, FRIENDLY, TYPE_KNOWN, STAB,
    EFFECT, IMMUNE, RESISTED, SUPER, SPEED_KNOWN, SPEED_EDGE, DAMAGE_KNOWN, DAMAGE, KO,
    SWITCH_PRESSURE, SWITCH_KNOWN, TARGET_ROW, FEATURES
};
enum { ACTION_WIDTH = 16, ROWS = 28 + 16 * 4 };

typedef struct {
    float direct[FEATURES];
    float project[FEATURES][ACTION_WIDTH], state[MEMORY][ACTION_WIDTH];
    float score[ACTION_WIDTH], partner[ACTION_WIDTH];
} CandidateWeights;

enum BattleFeature {
    KO_CHANCE, EARLY_KO, ORDER, SPREAD_DAMAGE, FRIEND_HIT, SWITCH_COST, HEALTH_RISK,
    DEFENSIVE_TERA, REPEAT_PROTECT, UNDER_PRESSURE, FREE_SETUP, ALLY_ATTACK, PRIORITY_BLOCK,
    SUPPORT_ATTACK, SPREAD_PROTECTED, DOUBLE_PROTECT, BATTLE_FEATURES
};

typedef struct {
    CandidateWeights shared;
    float bonus[BATTLE_FEATURES];
} BattleWeights;

typedef struct {
    float bonus[BATTLE_FEATURES];
    float x[FEATURES], z[ACTION_WIDTH];
    double score;
} Candidate;

typedef struct {
    Candidate row[ROWS];
    const CandidateWeights *weights;
    int nonlinear, standalone, mechanics;
} CandidateTape;

typedef struct {
    float score[ROWS], z[ROWS][ACTION_WIDTH];
    CandidateWeights *weights;
} CandidateGradient;

int decode_actions(const Decoder *decoder, const float *hidden, const Decision *d, Policy *p,
                   const CandidateTape *t);
void actions_backward(const Decoder *decoder, Decoder *grad, const float *hidden, float *dh,
                      const Decision *d, const Policy *p, double dl, double de, double dv,
                      const CandidateTape *t, CandidateWeights *dw);
void prepare_actions(CandidateTape *t, const CandidateWeights *w, int variant,
                     const float *hidden, const Decision *d);
void candidates_prepare(CandidateTape *t, const CandidateWeights *w, int nonlinear,
                        const float *hidden, const Decision *d);
double candidate_score(const CandidateTape *t, int a, int b, int target);
void candidate_gradient(const CandidateTape *t, CandidateGradient *g, int a, int b, int target, double delta);
void candidates_finish(const CandidateTape *t, CandidateGradient *g, const float *hidden, float *dh);
