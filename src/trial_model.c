#include "trial_model.h"
#include "ppo_surrogate.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

void *representation(Weights *w, int inputs) { return w->input + (size_t)inputs * GATES; }

CandidateWeights *candidate_weights(const Trial *m, Weights *w) {
    return (CandidateWeights *)((Encoder *)representation(w,m->inputs) + 1);
}

// preserve the parent weights and optimizer moments during expansion
int trial_extend(Trial *m, int variant) {
    if (variant == m->variant) return 1;
    if (m->family != ENTITY_GRU || (m->variant && !(m->variant == 3 && variant == 4)) || variant < 1 || variant > 4 || !m->w) return 0;
    Weights **parts[] = {&m->w,&m->grad,&m->first,&m->second};
    Weights *next[4] = {0};
    size_t bytes = m->bytes + (variant == 4 ? sizeof(BattleWeights) : sizeof(CandidateWeights));
    int warm = m->variant == 3;
    if (warm) bytes -= sizeof(CandidateWeights);
    for (int i = 0; i < 4; i++) {
        if (!*parts[i]) continue;
        next[i] = calloc(1,bytes);
        if (!next[i]) {
            for (int j = 0; j < i; j++) free(next[j]);
            return 0;
        }
        memcpy(next[i],*parts[i],m->bytes);
    }
    for (int i = 0; i < 4; i++) {
        free(*parts[i]);
        *parts[i] = next[i];
    }
    m->variant = variant;
    m->bytes = bytes;
    if (!warm && variant >= 2) {
        CandidateWeights *w = candidate_weights(m,m->w);
        unsigned seed = m->seed;
        initialize_matrix(*w->project,FEATURES,ACTION_WIDTH,&seed);
        initialize_matrix(*w->state,MEMORY,ACTION_WIDTH,&seed);
    }
    return 1;
}

void trial_free(Trial *m) {
    free(m->w);
    free(m->grad);
    free(m->first);
    free(m->second);
    memset(m, 0, sizeof(*m));
}

int trial_allocate(Trial *m, int family, unsigned seed, int training) {
    if ((family != FLAT_GRU && family != ENTITY_GRU) || !seed)
        return 0;
    *m = (Trial){
        .family = family, .seed = seed, .inputs = family == ENTITY_GRU ? MEMORY : OBSERVATION_FLAT_SIZE};
    m->bytes = sizeof(Weights) + sizeof(float) * m->inputs * GATES +
               (family == ENTITY_GRU ? sizeof(Encoder) : sizeof(FlatEncoder));
    size_t bound = 5 * m->bytes + WINDOW * sizeof(Step) + MAX_STEPS * (sizeof(Decision) + sizeof(Policy));
    if (bound > 1024u * 1024 * 1024 || (family == ENTITY_GRU && m->bytes > 4000000))
        return 0;
    Weights *w = m->w = calloc(1, m->bytes);
    if (training) {
        m->grad = calloc(1, m->bytes);
        m->first = calloc(1, m->bytes);
        m->second = calloc(1, m->bytes);
    }
    if (!w || (training && (!m->grad || !m->first || !m->second))) {
        trial_free(m);
        return 0;
    }
    return 1;
}

int trial_create(Trial *m, int family, unsigned seed, int training) {
    if (!trial_allocate(m, family, seed, training))
        return 0;
    Weights *w = m->w;
    // identical initial recurrent and output matrices across families
    initialize_matrix(*w->decoder.weights, MEMORY, OUTPUTS, &seed);
    initialize_matrix(*w->recurrent, MEMORY, 2 * MEMORY, &seed);
    initialize_matrix(*w->candidate, MEMORY, MEMORY, &seed);
    initialize_matrix(w->input, m->inputs, GATES, &seed);
    if (family == ENTITY_GRU)
        encoder_init(representation(w, m->inputs), &seed);
    else {
        FlatEncoder *f = representation(w, m->inputs);
        initialize_matrix(*f->encode, OBS_POKEMON_FEATURES, EMBED, &seed);
        initialize_matrix(*f->decode, EMBED, OBS_POKEMON_FEATURES, &seed);
    }
    return 1;
}

static void flat_forward(const FlatEncoder *p, Step *s) {
    memcpy(s->x, s->tape.flat.raw, sizeof(s->x));
    for (int i = 0; i < 12; i++) {
        float *x = s->x + FIELD_SIZE + i * OBS_POKEMON_FEATURES;
        if (!x[0])
            continue;
        float *z = s->tape.flat.embedding[i];
        memcpy(z, p->bias, sizeof(p->bias));
        linear(x, *p->encode, z, OBS_POKEMON_FEATURES, EMBED);
        for (int j = 0; j < EMBED; j++)
            z[j] = tanhf(z[j]);
        linear(z, *p->decode, x, EMBED, OBS_POKEMON_FEATURES);
    }
}

static void flat_backward(const FlatEncoder *p, FlatEncoder *g, const Step *s, const float *dx) {
    for (int i = 0; i < 12; i++) {
        int offset = FIELD_SIZE + i * OBS_POKEMON_FEATURES;
        const float *x = s->tape.flat.raw + offset;
        if (!x[0])
            continue;
        const float *z = s->tape.flat.embedding[i];
        float dz[EMBED] = {0};
        linear_backward(z, *p->decode, dx + offset, *g->decode, dz, EMBED, OBS_POKEMON_FEATURES);
        for (int j = 0; j < EMBED; j++) {
            dz[j] *= 1 - z[j] * z[j];
            g->bias[j] += dz[j];
        }
        linear_backward(x, *p->encode, dz, *g->encode, NULL, OBS_POKEMON_FEATURES, EMBED);
    }
}

// sort move tokens and their legal flags together while retaining the original command indices
static void canonical_moves(Entities *tokens) {
    for (int i = 2; i < TOKENS; i += 5) {
        Entity *moves = tokens->rows + i + 1;
        int slot = tokens->active[0] == i ? 0 : tokens->active[1] == i ? 1 : -1;
        int position = moves[0].count - 3;
        for (int j = 1; j < 4; j++) {
            for (int k = j; k > 0 && moves[k].categories[position+1] < moves[k-1].categories[position+1]; k--) {
                Entity tmp = moves[k];
                moves[k] = moves[k-1];
                moves[k-1] = tmp;
                if (slot < 0) continue;
                for (int tera = 0; tera < 2; tera++) {
                    float *mask = tokens->rows[0].features + 14 * slot + 4 * tera;
                    float previous = mask[k-1];
                    mask[k-1] = mask[k];
                    mask[k] = previous;
                }
            }
        }
        for (int j = 0; j < 4; j++) {
            Entity *move = moves+j;
            move->categories[position] = move->categories[position+1];
            move->categories[position+1] = move->categories[position+2];
            move->count--;
        }
    }
}

int trial_forward(const Trial *m, const Decision *d, const float *previous, Step *s) {
    Weights *w = m->w;
    void *p = representation(w, m->inputs);
    float *raw = m->family == ENTITY_GRU ? s->x : s->tape.flat.raw;
    if (observation_flatten(raw, OBSERVATION_FLAT_SIZE, &d->obs) != OBSERVATION_FLAT_SIZE)
        return 0;
    if (m->family == ENTITY_GRU) {
        entity_tokens(&s->tape.entity.tokens, &d->obs, raw);
        if (m->variant >= 3) canonical_moves(&s->tape.entity.tokens);
        encoder_forward(p, &s->tape.entity, s->x);
    } else
        flat_forward(p, s);
    memcpy(s->previous, previous, sizeof(s->previous));
    memcpy(s->gates, w->bias, sizeof(w->bias));
    linear(s->x, w->input, s->gates, m->inputs, GATES);
    linear(previous, *w->recurrent, s->gates, MEMORY, 2 * MEMORY);
    for (int j = 0; j < 2 * MEMORY; j++)
        s->gates[j] = 1 / (1 + expf(-s->gates[j]));
    for (int j = 0; j < MEMORY; j++)
        s->reset[j] = s->gates[MEMORY + j] * previous[j];
    float *candidate = s->gates + 2 * MEMORY;
    linear(s->reset, *w->candidate, candidate, MEMORY, MEMORY);
    for (int j = 0; j < MEMORY; j++) {
        candidate[j] = tanhf(candidate[j]);
        s->hidden[j] = (1 - s->gates[j]) * candidate[j] + s->gates[j] * previous[j];
        if (!isfinite(s->hidden[j]))
            return 0;
    }
    if (m->variant) {
        prepare_actions(&s->candidates,candidate_weights(m,w),m->variant,s->hidden,d);
    }
    return decode_actions(&w->decoder,s->hidden,d,&s->policy,m->variant ? &s->candidates : NULL);
}

void trial_readout_backward(Trial *model, const Step *step, const Decision *decision,
                            float *hidden_gradient, double log_probability, double entropy, double value) {
    actions_backward(&model->w->decoder, &model->grad->decoder, step->hidden, hidden_gradient,
                     decision, &step->policy, log_probability, entropy, value,
                     model->variant ? &step->candidates : NULL,
                     model->variant ? candidate_weights(model, model->grad) : NULL);
}

void trial_backward(Trial *model, const Step *step, const Decision *decision,
                    float *hidden_gradient, double log_probability, double entropy, double value) {
    trial_readout_backward(model, step, decision, hidden_gradient, log_probability, entropy, value);
    trial_encoder_backward(model, step, hidden_gradient);
}

void trial_encoder_backward(Trial *m, const Step *s, float *dh) {
    Weights *w = m->w, *g = m->grad;
    float dg[GATES], dr[MEMORY] = {0}, dx[OBSERVATION_FLAT_SIZE] = {0};
    for (int j = 0; j < MEMORY; j++) {
        float z = s->gates[j], n = s->gates[2 * MEMORY + j];
        dg[j] = dh[j] * (s->previous[j] - n) * z * (1 - z);
        dg[2 * MEMORY + j] = dh[j] * (1 - z) * (1 - n * n);
        dh[j] *= z;
    }
    linear_backward(s->reset, *w->candidate, dg + 2 * MEMORY, *g->candidate, dr, MEMORY, MEMORY);
    for (int j = 0; j < MEMORY; j++) {
        float r = s->gates[MEMORY + j];
        dg[MEMORY + j] = dr[j] * s->previous[j] * r * (1 - r);
        dh[j] += dr[j] * r;
    }
    linear_backward(s->previous, *w->recurrent, dg, *g->recurrent, dh, MEMORY, 2 * MEMORY);
    for (int j = 0; j < GATES; j++)
        g->bias[j] += dg[j];
    linear_backward(s->x, w->input, dg, g->input, dx, m->inputs, GATES);
    void *p = representation(w, m->inputs), *gp = representation(g, m->inputs);
    if (m->family == ENTITY_GRU)
        encoder_backward(p, &s->tape.entity, dx, gp);
    else
        flat_backward(p, gp, s, dx);
}

int adam_step(float *w, float *g, float *a, float *b, size_t n, unsigned step, float rate, int count) {
    if (count <= 0 || !(rate > 0 && rate <= 0.01f) || !step || !w || !g || !a || !b)
        return 0;
    double sum = 0;
    for (size_t i = 0; i < n; i++)
        sum += (double)g[i] * g[i];
    if (!isfinite(sum))
        return 0;
    float scale = 1 / fmax(count, sqrt(sum));
    float s1 = 1 / (1 - pow(0.9, step)), s2 = 1 / (1 - pow(0.999, step));
    for (size_t i = 0; i < n; i++) {
        float v = g[i] * scale;
        a[i] = 0.9f * a[i] + 0.1f * v;
        b[i] = 0.999f * b[i] + 0.001f * v * v;
        w[i] -= rate * (a[i] * s1) / (sqrtf(b[i] * s2) + 1e-8f);
        if (!isfinite(w[i]) || !isfinite(a[i]) || !isfinite(b[i]))
            return 0;
        g[i] = 0;
    }
    return 1;
}

int trial_adam(Trial *m, float rate, int count) {
    if (!adam_step((float *)m->w, (float *)m->grad, (float *)m->first, (float *)m->second,
                   m->bytes / sizeof(float), m->updates + 1, rate, count))
        return 0;
    m->updates++;
    return 1;
}

static int replay(const Trial *m, const Decision *data, int count, Step *s, Policy *old, double *kl) {
    float hidden[MEMORY] = {0};
    double sum = 0;
    for (int i = 0; i < count; i++) {
        if (!trial_forward(m, data + i, hidden, s))
            return 0;
        memcpy(hidden, s->hidden, sizeof(hidden));
        double lp = likelihood(&s->policy, data + i);
        if (!isfinite(lp) || !isfinite(data[i].logp) || !isfinite(data[i].value))
            return 0;
        if (!kl) {
            if (fabs(lp - data[i].logp) > 1e-6 || fabs(s->policy.value - data[i].value) > 1e-6)
                return 0;
            old[i] = s->policy;
        } else
            sum += policy_distance(old + i, &s->policy);
    }
    if (kl)
        *kl = sum / count;
    return isfinite(sum);
}

int trial_update(Trial *m, const Decision *data, int count, int accepted, double reward, double *kl) {
    if (!m->grad || accepted < 1 || accepted > count || count > MAX_STEPS ||
        !(reward == 1 || reward == -1 || reward == 0))
        return 0;
    Step *steps = calloc(WINDOW, sizeof(Step));
    Policy *old = calloc(count, sizeof(Policy));
    int ok = 0;
    double advantage[MAX_STEPS], gae = 0;
    if (!steps || !old || !replay(m, data, count, steps, old, NULL))
        goto done;
    // bootstrap a capped prefix from the next behavior value
    for (int i = accepted - 1; i >= 0; i--) {
        double next = i + 1 == count ? reward : data[i + 1].value;
        gae = next - data[i].value + 0.95 * gae;
        advantage[i] = gae;
    }
    for (int epoch = 0; epoch < 2; epoch++) {
        float hidden[MEMORY] = {0};
        // parameters stay fixed until every window has contributed
        for (int start = 0; start < accepted; start += WINDOW) {
            int n = accepted - start < WINDOW ? accepted - start : WINDOW;
            for (int j = 0; j < n; j++) {
                if (!trial_forward(m, data + start + j, hidden, steps + j))
                    goto done;
                memcpy(hidden, steps[j].hidden, sizeof(hidden));
            }
            float dh[MEMORY] = {0};
            for (int j = n - 1; j >= 0; j--) {
                int i = start + j;
                const Policy *p = &steps[j].policy;
                ActionPpoSurrogate term;
                if (!action_record_ppo_surrogate(likelihood(p, data + i), data[i].logp, advantage[i], 0.2,
                                                 &term))
                    goto done;
                double target = data[i].value + advantage[i];
                trial_backward(m, steps + j, data + i, dh, -term.log_probability_gradient, -0.001,
                               p->value - target);
            }
        }
        if (!trial_adam(m, 0.00003f, accepted) || !replay(m, data, accepted, steps, old, kl) || *kl > 0.05)
            goto done;
    }
    m->consumed += accepted;
    ok = 1;
done:
    free(old);
    free(steps);
    return ok;
}
