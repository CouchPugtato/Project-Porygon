#include "candidates.h"
#include <math.h>
#include <string.h>

static double normalize(double *scores, int n) {
    double peak = -INFINITY, total = 0, entropy = 0;
    for (int i = 0; i < n; i++)
        peak = fmax(peak, scores[i]);
    if (!isfinite(peak))
        return NAN;
    for (int i = 0; i < n; i++)
        total += exp(scores[i] - peak);
    for (int i = 0; i < n; i++) {
        scores[i] = (scores[i] - peak) - log(total);
        if (isfinite(scores[i]))
            entropy -= exp(scores[i]) * scores[i];
    }
    return entropy;
}

static int action(const Policy *p, int pair, int slot) {
    if (!p->slots[slot])
        return -1;
    return slot ? 14 + pair % 14 : pair / 14;
}

static int allowed(const Decision *d, int slot, int local, int active) {
    return active ? d->obs.legal_mask[14 * slot + local] : local == 0;
}

int decode(const Decoder *decoder, const float *hidden, const Decision *d, Policy *p) {
    return decode_actions(decoder,hidden,d,p,NULL);
}

int decode_actions(const Decoder *decoder, const float *hidden, const Decision *d, Policy *p,
                   const CandidateTape *tape) {
    float logits[OUTPUTS];
    memcpy(logits, decoder->bias, sizeof(logits));
    linear(hidden, *decoder->weights, logits, MEMORY, OUTPUTS);
    memset(p, 0, sizeof(*p));
    p->value = tanh(logits[VALUE]);
    for (int s = 0; s < 2; s++)
        for (int j = 0; j < 14; j++)
            p->slots[s] |= !!d->obs.legal_mask[s * 14 + j];
    if (!p->slots[0] && !p->slots[1])
        return 0;
    if (d->request.forced_switch_any && p->slots[0] && p->slots[1]) {
        ActionMask mask;
        memcpy(mask.legal, d->obs.legal_mask, sizeof(mask.legal));
        if (!request_has_legal_joint_action_pair(&d->request, &mask))
            p->slots[1] = 0;
    }
    for (int i = 0; i < PAIRS; i++) {
        int a = action(p, i, 0), b = action(p, i, 1);
        p->pairs.logp[i] = -INFINITY;
        if (!allowed(d, 0, i / 14, p->slots[0]) || !allowed(d, 1, i % 14, p->slots[1]) ||
            !request_choice_pair_is_valid(&d->request, a >= 0, a, b >= 0, b))
            continue;
        p->pairs.logp[i] = a >= 0 && b >= 0 ? logits[i] : logits[LOCAL + (a >= 0 ? a : b)];
        if (tape && tape->standalone) p->pairs.logp[i] = 0;
        if (tape) p->pairs.logp[i] += candidate_score(tape,a,b,-1);
        FactorizedActionChoice choice;
        factorized_action_choice_from_flat_actions(&choice, a, b);
        for (int s = 0; s < 2; s++) {
            int local = action(p, i, s);
            if (local < 0 || local % 14 >= 8)
                continue;
            int move = local % 14 % 4;
            int mask = build_move_target_mask(&d->request, s, move);
            if (!mask)
                continue;
            p->conditional[i].mask[s] = mask;
            int base = TARGET + 16 * s + 4 * move;
            p->conditional[i].head[s] = base;
            TargetContext *ctx = &p->conditional[i].context[s];
            target_context_collect(&d->obs, &d->request, &choice, s, ctx);
            double *scores = p->conditional[i].logp[s];
            for (int j = 0; j < 4; j++) {
                scores[j] = -INFINITY;
                if (!(mask & (1 << j)))
                    continue;
                scores[j] = tape && tape->standalone ? 0 : logits[base + j];
                if (tape) scores[j] += candidate_score(tape,local,s ? a : b,j);
                if (tape && tape->standalone) continue;
                size_t indices[2], n = target_context_feature_indices(ctx, j, indices);
                for (size_t k = 0; k < n; k++)
                    scores[j] += decoder->context[indices[k]];
            }
            p->conditional[i].entropy[s] = normalize(scores, 4);
        }
    }
    p->pairs.entropy = normalize(p->pairs.logp, PAIRS);
    p->entropy = p->pairs.entropy;
    for (int i = 0; i < PAIRS; i++)
        for (int s = 0; s < 2; s++)
            p->entropy += exp(p->pairs.logp[i]) * p->conditional[i].entropy[s];
    return isfinite(p->entropy) && isfinite(p->value);
}

double likelihood(const Policy *p, const Decision *d) {
    int i = d->pair;
    if (i < 0 || i >= PAIRS)
        return -INFINITY;
    double lp = p->pairs.logp[i];
    for (int s = 0; s < 2; s++) {
        int j = d->target[s];
        if (j < 0 || j >= 4 || (!p->conditional[i].mask[s] && j))
            return -INFINITY;
        lp += p->conditional[i].logp[s][j];
    }
    return lp;
}

static int draw(const double *lp, int n, unsigned *seed) {
    double r = trial_random(seed) / 4294967296.0;
    int last = -1;
    for (int i = 0; i < n; i++)
        if (isfinite(lp[i])) {
            last = i;
            if ((r -= exp(lp[i])) < 0)
                break;
        }
    return last;
}

int select_turn(const Policy *p, Decision *d, unsigned *seed, char *command, size_t capacity) {
    int i = d->pair = draw(p->pairs.logp, PAIRS, seed);
    if (i < 0)
        return 0;
    FactorizedActionChoice c;
    factorized_action_choice_from_flat_actions(&c, action(p, i, 0), action(p, i, 1));
    for (int s = 0; s < 2; s++)
        d->target[s] = p->conditional[i].mask[s] ? draw(p->conditional[i].logp[s], 4, seed) : 0;
    c.slot0_target_index = d->target[0];
    c.slot1_target_index = d->target[1];
    d->value = p->value;
    d->logp = likelihood(p, d);
    return isfinite(d->logp) && factorized_choice_to_command(&d->request, &c, command, capacity);
}

double policy_distance(const Policy *old, const Policy *current) {
    double kl = 0;
    for (int i = 0; i < PAIRS; i++) {
        double lp = old->pairs.logp[i];
        if (!isfinite(lp))
            continue;
        double term = lp - current->pairs.logp[i];
        for (int s = 0; s < 2; s++) {
            if (old->conditional[i].mask[s] != current->conditional[i].mask[s])
                return INFINITY;
            if (!old->conditional[i].mask[s])
                continue;
            for (int j = 0; j < 4; j++) {
                double t = old->conditional[i].logp[s][j];
                if (isfinite(t))
                    term += exp(t) * (t - current->conditional[i].logp[s][j]);
            }
        }
        kl += exp(lp) * term;
    }
    return kl;
}

void decoder_backward(const Decoder *decoder, Decoder *grad, const float *hidden, float *dh,
                      const Decision *d, const Policy *p, double dlogp, double dentropy, double dvalue) {
    actions_backward(decoder,grad,hidden,dh,d,p,dlogp,dentropy,dvalue,NULL,NULL);
}

void actions_backward(const Decoder *decoder, Decoder *grad, const float *hidden, float *dh,
                      const Decision *d, const Policy *p, double dlogp, double dentropy, double dvalue,
                      const CandidateTape *tape, CandidateWeights *dw) {
    CandidateGradient g = {.weights=dw};
    float dy[OUTPUTS] = {0};
    dy[VALUE] = dvalue * (1 - p->value * p->value);
    for (int i = 0; i < PAIRS; i++) {
        double lp = p->pairs.logp[i];
        if (!isfinite(lp))
            continue;
        double mass = exp(lp);
        int head = p->slots[0] && p->slots[1] ? i : LOCAL + action(p, i, p->slots[1]);
        // joint logits also control how frequently each target distribution is visited
        double conditional = p->conditional[i].entropy[0] + p->conditional[i].entropy[1];
        double delta = dlogp * ((i == d->pair) - mass) + dentropy * mass * (conditional - lp - p->entropy);
        if (!tape || !tape->standalone) dy[head] += delta;
        if (tape) candidate_gradient(tape,&g,action(p,i,0),action(p,i,1),-1,delta);
        for (int s = 0; s < 2; s++) {
            if (!p->conditional[i].mask[s])
                continue;
            for (int j = 0; j < 4; j++) {
                double t = p->conditional[i].logp[s][j];
                if (!isfinite(t))
                    continue;
                double dt = -dentropy * mass * exp(t) * (t + p->conditional[i].entropy[s]);
                if (i == d->pair)
                    dt += dlogp * ((j == d->target[s]) - exp(t));
                if (tape) candidate_gradient(tape,&g,action(p,i,s),action(p,i,1-s),j,dt);
                if (tape && tape->standalone) continue;
                dy[p->conditional[i].head[s] + j] += dt;
                size_t indices[2],
                    n = target_context_feature_indices(&p->conditional[i].context[s], j, indices);
                for (size_t k = 0; k < n; k++)
                    grad->context[indices[k]] += dt;
            }
        }
    }
    for (int j = 0; j < OUTPUTS; j++)
        grad->bias[j] += dy[j];
    if (tape) candidates_finish(tape,&g,hidden,dh);
    linear_backward(hidden, *decoder->weights, dy, *grad->weights, dh, MEMORY, OUTPUTS);
}
