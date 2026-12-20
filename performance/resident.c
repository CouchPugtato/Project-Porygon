#include "batch.h"
#include "observation_builder.h"
#include "runtime_protocol.h"
#include "id_tables.h"
#include <stdlib.h>
#include <string.h>
#include "timing.h"
#include "temperature.h"
#include "action_mapper.h"
#include <math.h>

enum { SHORTLIST = 256, ALL_COMMANDS = PAIRS * 4 * 4, EXPANDED = 5 };
typedef struct {
    int pair, left, right;
    double logp;
    char command[256];
} Option;

static int searching;

static double temperature = 1;

typedef struct {
    RawBattleState state;
    Trajectory data;
    float hidden[MEMORY], proposed[MEMORY];
    char command[256];
    Option options[ALL_COMMANDS];
    int count;
    int pending, terminal, done;
    unsigned rng;
    double inference;
} Actor;

// rank complete commands including conditional target probabilities
static int shortlist(Actor *a, Decision *d, const Policy *p, const Step *step, char *json, int slot) {
    // every joint action with both target masks in live search
    const int limit=searching==EXPANDED?ALL_COMMANDS:searching>=2?SHORTLIST:12;
    int pair=d->pair, left=d->target[0], right=d->target[1];
    a->count=0;
    for (int i=0;i<PAIRS;i++) {
        if (!isfinite(p->pairs.logp[i])) continue;
        d->pair=i;
        for (int l=0;l<(p->conditional[i].mask[0]?4:1);l++)
            for (int r=0;r<(p->conditional[i].mask[1]?4:1);r++) {
                d->target[0]=l;
                d->target[1]=r;
                double lp=likelihood(p,d);
                if (!isfinite(lp)) continue;
                int k=a->count;
                while (k && a->options[k-1].logp<lp) k--;
                if (k==limit) continue;
                if (a->count<limit) a->count++;
                memmove(a->options+k+1,a->options+k,(a->count-k-1)*sizeof(Option));
                a->options[k]=(Option){i,l,r,lp,{0}};
            }
    }
    d->pair=pair;
    d->target[0]=left;
    d->target[1]=right;
    if (!a->count) return 0;
    json[strlen(json)-1]=0;
    printf("%d %s,\"logp\":%.12g,\"options\":[",slot,json,d->logp);
    for (int k=0;k<a->count;k++) {
        Option *o=a->options+k;
        int x=p->slots[0]?o->pair/14:-1, y=p->slots[1]?o->pair%14:-1;
        FactorizedActionChoice c;
        factorized_action_choice_from_flat_actions(&c,x,y<0?-1:14+y);
        c.slot0_target_index=o->left;
        c.slot1_target_index=o->right;
        if (!factorized_choice_to_command(&d->request,&c,o->command,sizeof(o->command))) return 0;
        printf("%s{\"action\":%d,\"action2\":%d,\"command\":\"%s\",\"logp\":%.12g}",
               k?",":"",x,y,o->command,o->logp);
    }
    if (searching==3 || searching==4) {
        printf("],\"embedding\":[");
        for (int i=0;i<MEMORY;i++) printf("%s%.8g",i?",":"",step->x[i]);
    }
    if (searching==4) {
        const EncoderTape *t=&step->tape.entity;
        int indices[4]={t->tokens.active[0],t->tokens.active[1],-1,-1};
        for (int i=0;i<6;i++) {
            const ObsPokemon *p=d->obs.opp_team+i;
            if (!p->active || p->fainted || p->active_slot<1 || p->active_slot>2) continue;
            // the first token owned by each pokemon precedes its moves
            for (int j=0;j<t->tokens.count;j++) if (t->tokens.rows[j].owner==6+i) {
                indices[p->active_slot+1]=j;
                break;
            }
        }
        printf("],\"memory\":[");
        for (int i=0;i<MEMORY;i++) printf("%s%.7g",i?",":"",step->hidden[i]);
        printf("],\"layers\":[");
        for (int l=0;l<=LAYERS;l++) {
            const Row *tokens=l==LAYERS?t->output:t->blocks[l].input;
            printf("%s[",l?",":"");
            for (int k=0;k<4;k++) {
                printf("%s[",k?",":"");
                for (int j=0;j<WIDTH;j++)
                    printf("%s%.6g",j?",":"",indices[k]<0?0.0:tokens[indices[k]][j]);
                printf("]");
            }
            printf("]");
        }
    }
    puts("]}");
    return 1;
}

static int process(Trial *model, Actor *a, Step *s, int slot, const char *line) {
    RuntimeMessage msg;
    Trajectory *t = &a->data;
    if (!a->rng || a->done || !runtime_message_parse(&msg, line)) return 0;
    if (!*t->battle) {
        if (msg.type != RUNTIME_MSG_BATTLE_START || !msg.is_doubles || !*msg.battle_id) return 0;
        memcpy(t->battle, msg.battle_id, sizeof(t->battle));
        return 1;
    }
    if (strcmp(t->battle, msg.battle_id)) return 0;
    if (a->pending >= 0) {
        if (msg.type != RUNTIME_MSG_DECISION || msg.accepted < 0 || msg.request_id != a->pending ||
            strcmp(a->command, msg.command)) return 0;
        // only accepted requests advance the recurrent state
        if (msg.accepted) {
            memcpy(a->hidden,a->proposed,sizeof(a->hidden));
            t->count++;
        } else {
            memset(t->steps+t->count,0,sizeof(Decision));
        }
        a->pending = -1;
    } else if (a->terminal) {
        if (msg.type != RUNTIME_MSG_BATTLE_END) return 0;
        a->done = 1;
        printf("%d {\"type\":\"episode_complete\",\"policy_tag\":\"entity_trial_v1\","
               "\"decisions\":%d,\"kernel_seconds\":%.9f}\n", slot, t->count, a->inference);
    } else if (msg.type == RUNTIME_MSG_EVENT) {
        raw_battle_state_update_from_event_line(&a->state, msg.line);
    } else if (msg.type == RUNTIME_MSG_REQUEST) {
        if (t->count >= MAX_STEPS || strlen(msg.payload) >= sizeof(msg.payload) - 1) return 0;
        Decision *d = t->steps + t->count;
        ActionMask mask;
        if (!parse_request_payload(&d->request, msg.payload, msg.request_id, 1) ||
            d->request.team_preview || d->request.wait ||
            !raw_battle_state_update_from_request(&a->state, &d->request) ||
            !build_action_mask_from_request(&mask, &d->request)) return 0;
        observation_from_raw_state(&d->obs, &a->state, &d->request, &mask);
        double start = wall_time();
        if (!trial_forward(model, d, a->hidden, s) || !temper_turn(&s->policy, temperature) ||
            !select_turn(&s->policy, d, &a->rng, a->command, sizeof(a->command))) return 0;
        a->inference += wall_time() - start;
        memcpy(a->proposed, s->hidden, sizeof(a->proposed));
        a->pending = msg.request_id;
        char json[1024];
        runtime_emit_action_json(json, sizeof(json), t->battle, a->pending,
                                 s->policy.slots[0] ? d->pair / 14 : -1,
                                 s->policy.slots[1] ? d->pair % 14 : -1, a->command);
        if (searching) return shortlist(a,d,&s->policy,s,json,slot);
        printf("%d %s\n", slot, json);
    } else if (msg.type == RUNTIME_MSG_TERMINAL && t->count) {
        if (!strcmp(msg.result, "win")) t->reward = 1;
        else if (!strcmp(msg.result, "loss")) t->reward = -1;
        else if (strcmp(msg.result, "draw")) return 0;
        if (msg.reward != t->reward) return 0;
        a->terminal = 1;
    } else return 0;
    return 1;
}

static int serve(Trial *model, Identity *id, int slots) {
    Actor *actors = calloc(slots, sizeof(Actor));
    Step *step = calloc(1, sizeof(Step));
    char line[65536];
    int clean = 0;
    Coaching coach = {0};
    const char *examples=getenv("PORYGON_COACH_FILE");
    if (!actors || !step) goto end;
    if (examples) {
        const char *span=getenv("PORYGON_COACH_SPAN");
        if (!span || sscanf(span,"%u %u %u",&coach.start,&coach.budget,&coach.focused)!=3 || coach.focused>256 || !coach.budget ||
            model->consumed<coach.start || !load_examples(NULL,step,&coach.examples,examples)) goto end;
        unsigned found=0;
        for (int i=0;i<coach.examples.count && found<coach.focused;i++)
            if (coach.examples.rows[i].first) coach.opening[found++]=i;
        if (found!=coach.focused) goto end;
    }
    printf("-1 {\"type\":\"ready\",\"consumed\":%u,\"updates\":%u}\n", model->consumed, model->updates);
    fflush(stdout);
    while (fgets(line, sizeof(line), stdin)) {
        int i, count, limit;
        unsigned seed;
        char *newline = strchr(line, '\n');
        if (!newline) break;
        *newline = 0;
        if (!strcmp(line, "quit")) {clean = 1; break;}
        if (!strcmp(line,"expanded") || !strcmp(line,"search") || !strcmp(line,"defense") || !strcmp(line,"residual") || !strcmp(line,"relations")) {
            if (searching || examples) break;
            searching=!strcmp(line,"expanded")?EXPANDED:!strcmp(line,"relations")?4:!strcmp(line,"residual")?3:!strcmp(line,"defense")?2:1;
            continue;
        }
        if (sscanf(line,"pick %d %d %d",&i,&count,&limit)==3) {
            if (!searching || i<0 || i>=slots) break;
            Actor *a=actors+i;
            if (!a->rng || a->pending<0 || count!=a->pending || limit<0 || limit>=a->count) break;
            Option *o=a->options+limit;
            strcpy(a->command,o->command);
            Decision *d=a->data.steps+a->data.count;
            d->pair=o->pair;
            d->target[0]=o->left;
            d->target[1]=o->right;
            d->logp=o->logp;
            a->count=0;
            continue;
        }
        if (sscanf(line, "begin %d %u", &i, &seed) == 2) {
            if (i < 0 || i >= slots || !seed || (actors[i].rng && !actors[i].done)) break;
            Actor *a = actors + i;
            memset(a, 0, sizeof(*a));
            raw_battle_state_init(&a->state, 1);
            a->pending = -1;
            a->rng = a->data.actor_seed = seed;
            printf("%d {\"type\":\"ready\"}\n", i);
        } else if (sscanf(line,"continuation %d %u",&i,&seed)==2) {
            if (i<0 || i>=slots || !seed || actors[i].pending>=0 || !actors[i].rng || actors[i].done) break;
            actors[i].rng=seed;
        } else if (sscanf(line, "update %d %d", &count, &limit) == 2) {
            Trajectory *batch[LANES];
            if (searching || temperature != 1 || count < 1 || count > slots || limit < 1) break;
            for (i = 0; i < slots; i++) {
                if (i < count && !actors[i].done) goto end;
                if (i >= count && actors[i].rng) goto end;
                batch[i] = &actors[i].data;
            }
            double start = wall_time(), kl = 0, gpu = device_seconds();
            unsigned before = model->consumed;
            if (!batch_update(model, batch, count, limit, &kl, examples ? &coach : NULL)) {
                fprintf(stderr, "batch rejected kl %.9g\n", kl);
                break;
            }
            printf("-1 {\"type\":\"update\",\"accepted\":%u,\"consumed\":%u,\"updates\":%u,"
                   "\"imitation_weight\":%.8g,\"kl\":%.12g,\"seconds\":%.9f,\"gpu\":%.9f}\n", model->consumed - before,
                   model->consumed, model->updates, coach.weight, kl, wall_time() - start, device_seconds() - gpu);
            for (i = 0; i < count; i++) actors[i].rng = actors[i].done = 0;
        } else if (!strncmp(line, "save ", 5)) {
            if (searching || !device_sync(model) || !save_trial(model, line + 5, id->contract)) break;
            puts("-1 {\"type\":\"saved\"}");
        } else if (line[0] >= '0' && line[0] < '0' + slots && line[1] == ' ') {
            i = line[0] - '0';
            if (!process(model, actors + i, step, i, line + 2)) break;
        } else break;
        fflush(stdout);
    }
end:
    free(coach.examples.rows);
    free(step);
    free(actors);
    return clean;
}

int main(int argc, char **argv) {
    if ((argc < 6 || argc > 8) || !id_tables_init()) return 1;
    if (argc >= 7) {
        char *end;
        temperature = strtod(argv[6], &end);
        if (end == argv[6] || *end || !(temperature == 0 || temperature == 0.25 || temperature == 0.5 ||
            temperature == 0.75 || temperature == 1)) return 1;
    }
    int slots = atoi(argv[3]);
    if (slots < 1 || slots > LANES) return 1;
    Trial model = {0};
    Identity id;
    if (!load_trial(&model, argv[1], &id, 1) || strcmp(id.contract, argv[2]) || model.family != ENTITY_GRU)
        return 1;
    if (argc == 8 && (strlen(argv[7]) != 1 || !trial_extend(&model,argv[7][0]-'0'))) {
        trial_free(&model);
        return 1;
    }
    if (strcmp(argv[4], "cpu") && !device_open(argv[5], !strcmp(argv[4], "mixed"))) return 1;
    int ok = serve(&model, &id, slots);
    trial_free(&model);
    device_close();
    return ok ? 0 : 1;
}
