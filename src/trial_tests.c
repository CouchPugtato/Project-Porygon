#include "trial_store.h"
#include "id_tables.h"
#include "temperature.h"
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

static void temperatures(void) {
    Policy *p = &a->policy;
    memset(p,0,sizeof(*p));
    for (int i=0;i<PAIRS;i++) p->pairs.logp[i] = -INFINITY;
    p->pairs.logp[0] = log(0.6);
    p->pairs.logp[1] = log(0.4);
    p->conditional[0].mask[0] = 3;
    for (int j=0;j<4;j++) p->conditional[0].logp[0][j] = j<2 ? log(0.5) : -INFINITY;
    b->policy = *p;
    CHECK(temper_turn(p,1) && !memcmp(p,&b->policy,sizeof(*p)));
    CHECK(!temper_turn(p,-1));
    CHECK(temper_turn(p,0.5) && fabs(exp(p->pairs.logp[1])-16./34) < 1e-10);
    CHECK(temper_turn(&b->policy,0) && b->policy.pairs.logp[1] == 0);
    CHECK(b->policy.entropy == 0 && p->entropy > 0);
    CHECK(!isfinite(b->policy.pairs.logp[0]) && !isfinite(b->policy.pairs.logp[2]));
}

static ObsPokemon known(const char *name, int slot) {
    int id = species_id_from_name(name);
    return (ObsPokemon){.known=1,.active=slot>0,.active_slot=slot,.hp_frac=1,.species_id=id,
        .species_known_mode=1,.type1_known_mode=1,.type2_known_mode=1,
        .type1_id=species_type1_from_id(id),.type2_id=species_type2_from_id(id)};
}

static void permutation(Trial *m, Decision d) {
    int ids[] = {move_id_from_name("thunderbolt"),move_id_from_name("protect"),
                 move_id_from_name("surf"),move_id_from_name("quickattack")};
    for (int pass=0;pass<2;pass++) {
        ObsPokemon *p = d.obs.self_team;
        for (int j=0;j<4;j++) {
            int k = pass ? 3-j : j;
            d.request.active[0].move_id[j] = p->move_id[j] = ids[k];
            d.request.active[0].move_target[j] = k == 1 ? REQUEST_TARGET_SELF :
                k == 2 ? REQUEST_TARGET_ALL_ADJACENT : REQUEST_TARGET_NORMAL;
            p->move_type_id[j] = move_type_from_id(ids[k]);
            p->move_pp_frac[j] = 0.25f*(k+1);
            p->move_disabled[j] = k == 2;
            d.obs.legal_mask[j] = k != 2;
            d.obs.legal_mask[j+4] = k == 0;
        }
        CHECK(trial_forward(m,&d,zero,pass ? b : a));
    }
    CHECK(!memcmp(a->hidden,b->hidden,sizeof(a->hidden)));
    for (int i=0;i<PAIRS;i++) {
        int local = i/14;
        int other = local >= 8 ? i : (local/4*4+3-local%4)*14+i%14;
        double lp = a->policy.pairs.logp[i], mapped = b->policy.pairs.logp[other];
        CHECK(lp == mapped || fabs(lp-mapped) < 1e-9);
        if (!isfinite(lp)) continue;
        for (int s=0;s<2;s++)
            for (int j=0;j<4;j++) {
                double x = a->policy.conditional[i].logp[s][j], y = b->policy.conditional[other].logp[s][j];
                CHECK(x == y || fabs(x-y) < 1e-9);
            }
    }
}

static void actions_test(int variant) {
    Trial m = {0}, copy = {0};
    Decision d = fixture();
    d.obs.self_team[0] = known("pikachu",1);
    d.obs.self_team[1] = known("lapras",2);
    d.obs.self_team[2] = known("gyarados",0);
    d.obs.opp_team[0] = known("gyarados",1);
    d.obs.opp_team[1] = known("garchomp",2);
    d.request.active[0].move_id[0] = move_id_from_name("thunderbolt");
    d.request.active_team_idx_known[0] = 1;
    d.request.side_stats_spa[0] = 180;
    d.request.side_stats_spe[0] = 250;
    d.request.active[1].move_id[0] = move_id_from_name("icebeam");
    d.request.active_team_idx_known[1] = 1;
    d.request.active_team_idx[1] = 1;
    d.request.side_stats_spa[1] = 190;
    d.request.side_stats_spe[1] = 110;
    d.target[1] = 3;
    CHECK(trial_create(&m,ENTITY_GRU,37,1));
    CHECK(trial_forward(&m,&d,zero,a));
    CHECK(trial_extend(&m,variant) && trial_forward(&m,&d,zero,b));
    if (variant != 3) CHECK(!memcmp(&a->policy,&b->policy,sizeof(Policy)));
    CandidateTape *t = &b->candidates;
    CHECK(t->row[30].x[SUPER] && t->row[30].x[EFFECT] == 1 && t->row[30].x[STAB]);
    CHECK(t->row[30].x[SPEED_EDGE] > 0 && t->row[30].x[KO] && t->row[30].x[SPECIAL]);
    CHECK(t->row[31].x[IMMUNE] && !t->row[31].x[DAMAGE] && !t->row[31].x[KO]);
    CHECK(t->row[10].x[SWITCH_KNOWN] && t->row[10].x[SWITCH_PRESSURE] > 0);
    d.obs.opp_team[0].species_known_mode = d.obs.opp_team[0].type1_known_mode = 0;
    CHECK(trial_forward(&m,&d,zero,b));
    CHECK(!t->row[30].x[TYPE_KNOWN] && !t->row[30].x[DAMAGE_KNOWN] && !t->row[30].x[SPEED_KNOWN]);
    d.obs.opp_team[0] = known("gyarados",1);
    CandidateWeights *w = candidate_weights(&m,m.w);
    if (variant > 1) {
        w->score[0] = 0.3f;
        w->partner[1] = -0.4f;
    }
    float dh[MEMORY] = {0};
    objective(&m,&d);
    CHECK(fabs(candidate_score(t,0,14,-1)-candidate_score(t,14,0,-1)) < 1e-6);
    trial_backward(&m,b,&d,dh,-1,-0.12,0.31);
    trial_backward(&m,a,&d,dh,0,0,0);
    difference(&m,&d,w->direct,FEATURES,"mechanics");
    if (variant > 1) {
        difference(&m,&d,*w->project,FEATURES*ACTION_WIDTH,"candidate projection");
        difference(&m,&d,*w->state,MEMORY*ACTION_WIDTH,"candidate state");
        difference(&m,&d,w->score,ACTION_WIDTH,"candidate readout");
        difference(&m,&d,w->partner,ACTION_WIDTH,"partner");
    }
    memset(m.grad,0,m.bytes);
    if (variant != 3) policy(&m,d);
    // overfit the new scorer in isolation
    for (int i=0;i<400;i++) {
        CHECK(trial_forward(&m,&d,zero,a));
        memset(dh,0,sizeof(dh));
        trial_backward(&m,a,&d,dh,-1,0,0);
        memset(m.grad,0,m.bytes-sizeof(CandidateWeights));
        CHECK(trial_adam(&m,0.01f,1));
    }
    CHECK(trial_forward(&m,&d,zero,a));
    printf("variant %d fit %.5f\n",variant,exp(likelihood(&a->policy,&d)));
    printf("pair %.5f targets %.5f %.5f\n",exp(a->policy.pairs.logp[0]),
           exp(a->policy.conditional[0].logp[0][2]),exp(a->policy.conditional[0].logp[1][3]));
    CHECK(a->policy.conditional[0].logp[0][2] > log(0.94));
    CHECK(likelihood(&a->policy,&d) > log(0.8));
    if (variant == 3) {
        permutation(&m,d);
        Decision forced = d;
        memset(forced.obs.legal_mask,0,sizeof(forced.obs.legal_mask));
        forced.obs.legal_mask[10] = forced.obs.legal_mask[24] = 1;
        forced.request.forced_switch_any = forced.request.force_switch[0] = forced.request.force_switch[1] = 1;
        CHECK(trial_forward(&m,&forced,zero,a));
        char cmd[256];
        unsigned seed = 1;
        CHECK(select_turn(&a->policy,&forced,&seed,cmd,sizeof(cmd)));
        CHECK(!strcmp(cmd,"/choose switch 3, pass") && forced.logp == 0);
    }
    const char *contract = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    const char *file = "candidate_trial_test.tmp";
    Identity id;
    CHECK(save_trial(&m,file,contract) && load_trial(&copy,file,&id,1));
    CHECK(copy.variant == variant && copy.bytes == m.bytes && !memcmp(copy.w,m.w,m.bytes));
    CHECK(!memcmp(copy.first,m.first,m.bytes) && !memcmp(copy.second,m.second,m.bytes));
    CHECK(!trial_extend(&copy,variant == 1 ? 2 : 1));
    CHECK(!remove(file));
    trial_free(&copy);
    trial_free(&m);
}

static void native_mechanics(void) {
    CHECK(public_level("Pikachu, L83, M")==83 && public_level("Pikachu, F")==100);
    CHECK(!public_level("Pikachu, L600") && !public_level(NULL));
    Decision d=fixture();
    int levels[6]={0};
    strcpy(d.request.raw_json,"{\"side\":{\"pokemon\":[{\"details\":\"Pikachu, L81\"},{\"details\":\"Lapras, L78, M\"}]}}");
    request_levels(&d.request,levels);
    CHECK(levels[0]==81 && levels[1]==78);
    d.obs.weather_id=0;
    d.obs.self_team[0]=known("charizard",1);
    d.obs.self_team[1]=known("lapras",2);
    d.obs.opp_team[0]=known("snorlax",1);
    d.obs.opp_team[1]=known("gyarados",2);
    for (int i=0;i<2;i++) d.obs.self_team[i].level=d.obs.opp_team[i].level=80;
    d.request.active_team_idx_known[0]=1;
    d.request.active[0].move_id[0]=move_id_from_name("flamethrower");
    d.request.side_stats_spa[0]=145;
    d.request.side_stats_spe[0]=190;
    Trial m={0};
    CHECK(trial_create(&m,ENTITY_GRU,43,1) && trial_extend(&m,3));
    CHECK(trial_extend(&m,4) && trial_forward(&m,&d,zero,a));
    const float *x=a->candidates.row[30].x;
    float damage=x[DAMAGE];
    CHECK(damage>0 && x[SPEED_EDGE]>0);
    d.obs.weather_id=2;
    d.obs.trick_room=1;
    d.obs.opp_side.light_screen=1;
    CHECK(trial_forward(&m,&d,zero,a));
    CHECK(fabs(x[DAMAGE]*3-damage)<0.0001 && x[SPEED_EDGE]<0);
    d.obs.opp_team[0].level=55;
    CHECK(trial_forward(&m,&d,zero,a) && x[DAMAGE]*3>damage);
    d.obs.opp_team[0].item_id=item_id_from_name("assaultvest");
    d.obs.opp_team[0].item_known_mode=0;
    prepare_actions(&b->candidates,candidate_weights(&m,m.w),4,a->hidden,&d);
    CHECK(!memcmp(a->candidates.row,b->candidates.row,sizeof(a->candidates.row)));
    BattleWeights *w=(BattleWeights *)candidate_weights(&m,m.w);
    w->bonus[ORDER]=0.2f;
    float dh[MEMORY]={0};
    objective(&m,&d);
    trial_backward(&m,b,&d,dh,-1,-0.12,0.31);
    trial_backward(&m,a,&d,dh,0,0,0);
    difference(&m,&d,w->bonus,BATTLE_FEATURES,"battle features");
    permutation(&m,d);
    trial_free(&m);
}

int main(void) {
    CHECK(id_tables_init());
    a = calloc(1, sizeof(Step));
    b = calloc(1, sizeof(Step));
    CHECK(a && b);
    learn(ENTITY_GRU);
    learn(FLAT_GRU);
    recovery();
    temperatures();
    native_mechanics();
    for (int i=1;i<=3;i++) actions_test(i);
    free(a);
    free(b);
    puts("entity trial tests passed");
    return 0;
}
