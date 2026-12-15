#include "trial_store.h"
#include "id_tables.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expr)                                                                                          \
    do {                                                                                                     \
        if (!(expr)) {                                                                                       \
            fprintf(stderr, "failed line %d %s\n", __LINE__, #expr);                                         \
            exit(1);                                                                                         \
        }                                                                                                    \
    } while (0)

static Decision fixture(void) {
    Decision d = {0};
    observation_fill_demo(&d.obs);
    memset(d.obs.legal_mask, 0, 28);
    d.request.is_doubles = 1;
    for (int s = 0; s < 2; s++) {
        d.obs.self_team[s].known = 1;
        d.obs.self_team[s].active = 1;
        d.obs.self_team[s].active_slot = s + 1;
        d.obs.self_team[s].fainted = 0;
        d.request.slot_present[s] = 1;
        d.request.slot_needs_choice[s] = 1;
        d.request.active[s].move_target[0] = REQUEST_TARGET_NORMAL;
        d.request.active[s].move_id[0] = move_id_from_name("tackle");
        d.obs.legal_mask[14 * s] = d.obs.legal_mask[14 * s + 4] = d.obs.legal_mask[14 * s + 10] = 1;
        d.target[s] = 2;
    }
    return d;
}

static float zero[MEMORY];
static Step *a, *b;

static double objective(Trial *m, Decision *d) {
    CHECK(trial_forward(m, d, zero, a));
    CHECK(trial_forward(m, d, a->hidden, b));
    return -likelihood(&b->policy, d) + 0.31 * b->policy.value - 0.12 * b->policy.entropy;
}

static void difference(Trial *m, Decision *d, float *param, int count, const char *name) {
    size_t offset = ((char *)param - (char *)m->w) / sizeof(float);
    float *grad = (float *)m->grad + offset;
    int index = 0;
    for (int i = 1; i < count; i++)
        if (fabs(grad[i]) > fabs(grad[index]))
            index = i;
    float x = param[index], eps = 0.001f;
    param[index] = x + eps;
    double plus = objective(m, d);
    param[index] = x - eps;
    double minus = objective(m, d);
    param[index] = x;
    double estimate = (plus - minus) / (2 * eps);
    double error = fabs(estimate - grad[index]);
    printf("%s analytic %.7f numeric %.7f\n", name, grad[index], estimate);
    CHECK(fabs(grad[index]) > 1e-7 && error < 0.0015 + 0.04 * fabs(estimate));
}

static void gradients(Trial *m, Decision *d) {
    float dh[MEMORY] = {0};
    objective(m, d);
    trial_backward(m, b, d, dh, -1, -0.12, 0.31);
    trial_backward(m, a, d, dh, 0, 0, 0);
    difference(m, d, m->w->decoder.bias + TARGET, 4, "target");
    difference(m, d, m->w->decoder.bias + VALUE, 1, "value");
    difference(m, d, *m->w->recurrent, 2 * MEMORY * MEMORY, "recurrent");
    difference(m, d, m->w->input, m->inputs * GATES, "input");
    if (m->family == ENTITY_GRU) {
        Encoder *e = representation(m->w, m->inputs);
        Block *p = e->blocks;
        difference(m, d, *p->q, WIDTH * WIDTH, "query");
        difference(m, d, *p->k, WIDTH * WIDTH, "key");
        difference(m, d, *p->v, WIDTH * WIDTH, "value projection");
        difference(m, d, *p->out, WIDTH * WIDTH, "output");
        difference(m, d, p->ownership, HEADS, "ownership");
        difference(m, d, p->attention.scale, WIDTH, "norm");
        difference(m, d, *p->up, INNER * WIDTH, "feed");
        difference(m, d, *p->down, INNER * WIDTH, "down");
        difference(m, d, *e->embedding, VOCAB * EMBED, "embedding");
        difference(m, d, *e->read, READOUT * MEMORY, "readout");
    } else {
        FlatEncoder *f = representation(m->w, m->inputs);
        difference(m, d, *f->encode, OBS_POKEMON_FEATURES * EMBED, "flat encoder");
    }
    memset(m->grad, 0, m->bytes);
}

static void tokens(Trial *m, Decision *d) {
    CHECK(trial_forward(m, d, zero, a));
    EncoderTape *t = &a->tape.entity;
    CHECK(t->tokens.count == 62 && t->tokens.active[0] == 2 && t->tokens.active[1] == 7);
    CHECK(t->tokens.rows[3].owner == 0 && t->tokens.rows[8].owner == 1);
    CHECK(t->tokens.rows[3].categories[3] != t->tokens.rows[4].categories[3]);
    CHECK(t->tokens.rows[32].features[0] == d->obs.opp_team[0].known);
    Encoder *e = representation(m->w, m->inputs);
    float first[MEMORY], second[MEMORY];
    t->tokens.count = 2;
    t->tokens.active[0] = t->tokens.active[1] = -1;
    encoder_forward(e, t, first);
    t->tokens.rows[2].features[1] = NAN;
    encoder_forward(e, t, second);
    CHECK(!memcmp(first, second, sizeof(first)));
    BlockTape *u = t->blocks;
    double dot = 0;
    for (int j = 0; j < 16; j++)
        dot += u->q[0][j] * (u->k[1][j] - u->k[0][j]);
    double prob = 1 / (1 + exp(dot / 4));
    CHECK(fabs(u->attention[0][0][0] - prob) < 1e-6);
    CHECK(fabs(u->mix[0][0] - prob * u->v[0][0] - (1 - prob) * u->v[1][0]) < 1e-6);
    t->tokens.count = 0;
    encoder_forward(e, t, first);
    for (int i = 0; i < MEMORY; i++)
        CHECK(first[i] == 0);
}

static void policy(Trial *m, Decision d) {
    CHECK(trial_forward(m, &d, zero, a));
    Policy *p = &a->policy;
    CHECK(!isfinite(p->pairs.logp[4 * 14 + 4]) && !isfinite(p->pairs.logp[10 * 14 + 10]));
    double mass = 0, h = 0;
    for (int i = 0; i < 196; i++)
        for (int j = 0; j < 4; j++)
            for (int k = 0; k < 4; k++) {
                d.pair = i;
                d.target[0] = j;
                d.target[1] = k;
                double lp = likelihood(p, &d);
                if (isfinite(lp)) {
                    mass += exp(lp);
                    h -= lp * exp(lp);
                }
            }
    CHECK(fabs(mass - 1) < 1e-10 && fabs(h - p->entropy) < 1e-10);
    m->w->decoder.bias[TARGET + 2] -= 150;
    CHECK(trial_forward(m, &d, zero, b));
    CHECK(b->policy.conditional[0].logp[0][2] < -100 && isfinite(b->policy.conditional[0].logp[0][2]));
    CHECK(policy_distance(p, &b->policy) > 0 && policy_distance(p, p) == 0);
    m->w->decoder.bias[TARGET + 2] = 0;
    memset(d.obs.legal_mask, 0, 28);
    d.obs.legal_mask[24] = 1;
    d.request.forced_switch_any = 1;
    d.request.force_switch[1] = 1;
    unsigned seed = 13;
    char cmd[256];
    CHECK(trial_forward(m, &d, zero, a) && select_turn(p, &d, &seed, cmd, sizeof(cmd)));
    CHECK(d.logp == 0 && !strcmp(cmd, "/choose pass, switch 3"));
    d.obs.legal_mask[10] = 1;
    d.request.force_switch[0] = 1;
    CHECK(trial_forward(m, &d, zero, a) && select_turn(p, &d, &seed, cmd, sizeof(cmd)));
    CHECK(d.logp == 0 && !strcmp(cmd, "/choose switch 3, pass"));
}

static void learn(int family) {
    Trial m;
    Decision d = fixture();
    CHECK(trial_create(&m, family, 17, 1));
    printf("family %d parameters %zu\n", family, m.bytes / 4);
    if (family == ENTITY_GRU)
        tokens(&m, &d);
    gradients(&m, &d);
    policy(&m, d);
    CHECK(trial_forward(&m, &d, zero, a));
    d.logp = likelihood(&a->policy, &d);
    d.value = a->policy.value;
    double kl = 0;
    CHECK(trial_update(&m, &d, 1, 1, -1, &kl));
    CHECK(trial_forward(&m, &d, zero, a));
    CHECK(likelihood(&a->policy, &d) < d.logp && a->policy.value < d.value);
    CHECK(!trial_update(&m, &d, 1, 1, 1, &kl));
    trial_free(&m);
    CHECK(trial_create(&m, family, 17, 1));
    CHECK(trial_update(&m, &d, 1, 1, 1, &kl));
    CHECK(trial_forward(&m, &d, zero, a));
    CHECK(likelihood(&a->policy, &d) > d.logp && a->policy.value > d.value);
    CHECK(m.first->decoder.bias[TARGET + 2] != 0 && m.first->decoder.bias[VALUE] != 0);
    CHECK(a->policy.conditional[0].logp[0][2] > log(1.0 / 3));
    double recurrent_change = 0, encoder_change = 0;
    for (int i = 0; i < m.inputs * GATES; i++) recurrent_change += fabs(m.first->input[i]);
    float *encoder_moments = representation(m.first, m.inputs);
    size_t encoder_count = m.family == ENTITY_GRU ? sizeof(Encoder) / sizeof(float) :
                                                   sizeof(FlatEncoder) / sizeof(float);
    for (size_t i = 0; i < encoder_count; i++) encoder_change += fabs(encoder_moments[i]);
    CHECK(recurrent_change > 0 && encoder_change > 0);
    for (int i = 0; i < 32; i++) {
        float dh[MEMORY] = {0};
        trial_backward(&m, a, &d, dh, -1, 0, a->policy.value - 1);
        CHECK(trial_adam(&m, 0.001f, 1));
        CHECK(trial_forward(&m, &d, zero, a));
        if (likelihood(&a->policy, &d) > -0.1 && a->policy.value > 0.9)
            break;
    }
    printf("overfit probability %.6f value %.6f\n", exp(likelihood(&a->policy, &d)), a->policy.value);
    CHECK(likelihood(&a->policy, &d) > -0.1 && a->policy.value > 0.9);
    trial_free(&m);
}

static void recovery(void) {
    Trial m, resumed;
    Identity id;
    const char *checkpoint = "entity_recovery_test.tmpbin";
    const char *sequence = "entity_recovery_test.tmpseq";
    const char *contract = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    Trajectory *t = calloc(1, sizeof(*t));
    CHECK(t && trial_create(&m, ENTITY_GRU, 38, 1));
    Decision d = fixture();
    CHECK(trial_forward(&m, &d, zero, a));
    d.logp = likelihood(&a->policy, &d);
    d.value = a->policy.value;
    double kl;
    CHECK(trial_update(&m, &d, 1, 1, 1, &kl));
    CHECK(save_trial(&m, checkpoint, contract));
    CHECK(load_trial(&resumed, checkpoint, &id, 1));
    CHECK(resumed.updates == 2 && resumed.consumed == 1 && !strcmp(id.contract, contract));
    t->policy = id;
    t->count = WINDOW + 1;
    t->reward = -1;
    float h[MEMORY] = {0};
    for (int i = 0; i < t->count; i++) {
        CHECK(trial_forward(&m, &d, h, a));
        memcpy(h, a->hidden, sizeof(h));
        d.logp = likelihood(&a->policy, &d);
        d.value = a->policy.value;
        t->steps[i] = d;
    }
    CHECK(save_trajectory(t, sequence));
    CHECK(trial_update(&m, t->steps, t->count, t->count, t->reward, &kl));
    memset(t, 0, sizeof(*t));
    CHECK(load_trajectory(t, sequence, &id));
    CHECK(trial_update(&resumed, t->steps, t->count, t->count, t->reward, &kl));
    CHECK(!memcmp(m.w, resumed.w, m.bytes) && !memcmp(m.first, resumed.first, m.bytes) &&
          !memcmp(m.second, resumed.second, m.bytes) && m.consumed == resumed.consumed);
    id.updates++;
    CHECK(!load_trajectory(t, sequence, &id));
    trial_free(&m);
    trial_free(&resumed);
    FILE *f = fopen(checkpoint, "ab");
    CHECK(f && fputc(1, f) != EOF && !fclose(f));
    CHECK(!load_trial(&m, checkpoint, &id, 1));
    CHECK(!remove(checkpoint) && !remove(sequence));
    free(t);
}

int main(void) {
    CHECK(id_tables_init());
    a = calloc(1, sizeof(Step));
    b = calloc(1, sizeof(Step));
    CHECK(a && b);
    learn(ENTITY_GRU);
    learn(FLAT_GRU);
    recovery();
    free(a);
    free(b);
    puts("entity trial tests passed");
    return 0;
}
