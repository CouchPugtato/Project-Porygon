#include "batch.h"
#include "observation_builder.h"
#include "runtime_protocol.h"
#include "id_tables.h"
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include "timing.h"
#include "temperature.h"
#include "action_mapper.h"
#include <math.h>

enum { SHORTLIST = 256, ALL_COMMANDS = PAIRS * 4 * 4, EXPANDED = 5 };
typedef struct {
    int pair, left, right;
    double logp;
} Option;

static int compare_options(const void *first, const void *second) {
    const Option *left = first, *right = second;
    if (left->logp != right->logp) return left->logp > right->logp ? -1 : 1;
    if (left->pair != right->pair) return left->pair - right->pair;
    if (left->left != right->left) return left->left - right->left;
    return left->right - right->right;
}

static int searching;

static double temperature = 1;

typedef struct {
    RawBattleState state;
    float hidden[MEMORY], proposed[MEMORY];
    char command[256];
    int count;
    int pending, terminal, done;
    unsigned rng;
    double inference;
    Trajectory data;
    Option options[ALL_COMMANDS];
    char commands[ALL_COMMANDS][256];
} Actor;

// rank complete commands including conditional target probabilities
static int shortlist(Actor *actor, Decision *decision, const Policy *policy, const Step *step, char *json, int slot) {
    // every joint action with both target masks in live search
    const int limit=searching==EXPANDED?ALL_COMMANDS:searching>=2?SHORTLIST:12;
    const int originalPair = decision->pair, originalLeft = decision->target[0], originalRight = decision->target[1];
    actor->count = 0;
    for (int pair = 0; pair < PAIRS; pair++) {
        if (!isfinite(policy->pairs.logp[pair])) continue;
        decision->pair = pair;
        int leftCount = policy->conditional[pair].mask[0] ? 4 : 1;
        int rightCount = policy->conditional[pair].mask[1] ? 4 : 1;
        for (int left = 0; left < leftCount; left++) {
            for (int right = 0; right < rightCount; right++) {
                decision->target[0] = left;
                decision->target[1] = right;
                double logProbability = likelihood(policy, decision);
                if (isfinite(logProbability))
                    actor->options[actor->count++] = (Option){pair, left, right, logProbability};
            }
        }
    }
    decision->pair = originalPair;
    decision->target[0] = originalLeft;
    decision->target[1] = originalRight;
    if (!actor->count) return 0;
    qsort(actor->options, actor->count, sizeof(Option), compare_options);
    if (actor->count > limit) actor->count = limit;
    json[strlen(json)-1]=0;
    printf("%d %s,\"logp\":%.12g,\"options\":[",slot,json,decision->logp);
    for (int rank=0;rank<actor->count;rank++) {
        Option *option=actor->options+rank;
        int firstAction=policy->slots[0]?option->pair/14:-1, secondAction=policy->slots[1]?option->pair%14:-1;
        FactorizedActionChoice choice;
        factorized_action_choice_from_flat_actions(&choice,firstAction,secondAction<0?-1:14+secondAction);
        choice.slot0_target_index=option->left;
        choice.slot1_target_index=option->right;
        if (!factorized_choice_to_command(&decision->request,&choice,actor->commands[rank],sizeof(actor->commands[rank]))) return 0;
        printf("%s{\"action\":%d,\"action2\":%d,\"command\":\"%s\",\"logp\":%.12g}",
               rank?",":"",firstAction,secondAction,actor->commands[rank],option->logp);
    }
    if (searching==3 || searching==4) {
        printf("],\"embedding\":[");
        for (int feature=0;feature<MEMORY;feature++) printf("%s%.8g",feature?",":"",step->x[feature]);
    }
    if (searching==4) {
        const EncoderTape *encoder=&step->tape.entity;
        int indices[4]={encoder->tokens.active[0],encoder->tokens.active[1],-1,-1};
        for (int index=0;index<6;index++) {
            const ObsPokemon *opponent=decision->obs.opp_team+index;
            if (!opponent->active || opponent->fainted || opponent->active_slot<1 || opponent->active_slot>2) continue;
            // the first token owned by each pokemon precedes its moves
            for (int column=0;column<encoder->tokens.count;column++) if (encoder->tokens.rows[column].owner==6+index) {
                indices[opponent->active_slot+1]=column;
                break;
            }
        }
        printf("],\"memory\":[");
        for (int index=0;index<MEMORY;index++) printf("%s%.7g",index?",":"",step->hidden[index]);
        printf("],\"layers\":[");
        for (int layer=0;layer<=LAYERS;layer++) {
            const Row *tokens=layer==LAYERS?encoder->output:encoder->blocks[layer].input;
            printf("%s[",layer?",":"");
            for (int position=0;position<4;position++) {
                printf("%s[",position?",":"");
                for (int column=0;column<WIDTH;column++)
                    printf("%s%.6g",column?",":"",indices[position]<0?0.0:tokens[indices[position]][column]);
                printf("]");
            }
            printf("]");
        }
    }
    puts("]}");
    return 1;
}

static int process(Trial *model, Actor *actor, Step *step, int slot, const char *line) {
    RuntimeMessage message;
    Trajectory *trajectory = &actor->data;
    if (!actor->rng || actor->done || !runtime_message_parse(&message, line)) return 0;
    if (!*trajectory->battle) {
        if (message.type != RUNTIME_MSG_BATTLE_START || !message.is_doubles || !*message.battle_id) return 0;
        memcpy(trajectory->battle, message.battle_id, sizeof(trajectory->battle));
        return 1;
    }
    if (strcmp(trajectory->battle, message.battle_id)) return 0;
    if (actor->pending >= 0) {
        if (message.type != RUNTIME_MSG_DECISION || message.accepted < 0 || message.request_id != actor->pending ||
            strcmp(actor->command, message.command)) return 0;
        // only accepted requests advance the recurrent state
        if (message.accepted) {
            memcpy(actor->hidden,actor->proposed,sizeof(actor->hidden));
            trajectory->count++;
        } else {
            memset(trajectory->steps+trajectory->count,0,sizeof(Decision));
        }
        actor->pending = -1;
    } else if (actor->terminal) {
        if (message.type != RUNTIME_MSG_BATTLE_END) return 0;
        actor->done = 1;
        printf("%d {\"type\":\"episode_complete\",\"policy_tag\":\"entity_trial_v1\","
               "\"decisions\":%d,\"kernel_seconds\":%.9f}\n", slot, trajectory->count, actor->inference);
    } else if (message.type == RUNTIME_MSG_EVENT) {
        raw_battle_state_update_from_event_line(&actor->state, message.line);
    } else if (message.type == RUNTIME_MSG_REQUEST) {
        if (trajectory->count >= MAX_STEPS || strlen(message.payload) >= sizeof(message.payload) - 1) return 0;
        Decision *decision = trajectory->steps + trajectory->count;
        memset(decision, 0, sizeof(*decision));
        ActionMask mask;
        if (!parse_request_payload(&decision->request, message.payload, message.request_id, 1) ||
            decision->request.team_preview || decision->request.wait ||
            !raw_battle_state_update_from_request(&actor->state, &decision->request) ||
            !build_action_mask_from_request(&mask, &decision->request)) return 0;
        observation_from_raw_state(&decision->obs, &actor->state, &decision->request, &mask);
        double start = wall_time();
        if (!trial_forward(model, decision, actor->hidden, step) || !temper_turn(&step->policy, temperature) ||
            !select_turn(&step->policy, decision, &actor->rng, actor->command, sizeof(actor->command))) return 0;
        actor->inference += wall_time() - start;
        memcpy(actor->proposed, step->hidden, sizeof(actor->proposed));
        actor->pending = message.request_id;
        char json[1024];
        runtime_emit_action_json(json, sizeof(json), trajectory->battle, actor->pending,
                                 step->policy.slots[0] ? decision->pair / 14 : -1,
                                 step->policy.slots[1] ? decision->pair % 14 : -1, actor->command);
        if (searching) return shortlist(actor,decision,&step->policy,step,json,slot);
        printf("%d %s\n", slot, json);
    } else if (message.type == RUNTIME_MSG_TERMINAL && trajectory->count) {
        if (!strcmp(message.result, "win")) trajectory->reward = 1;
        else if (!strcmp(message.result, "loss")) trajectory->reward = -1;
        else if (strcmp(message.result, "draw")) return 0;
        if (message.reward != trajectory->reward) return 0;
        actor->terminal = 1;
    } else return 0;
    return 1;
}

static int serve(Trial *model, Identity *id, int slots) {
    Actor *actors = calloc(slots, sizeof(Actor));
    Step *step = calloc(1, sizeof(Step));
    char line[65536];
    int clean = 0;
    Coaching coach = {0};
    BatchBuffer buffers[LANES] = {0};
    const char *examples=getenv("PORYGON_COACH_FILE");
    if (!actors || !step) goto end;
    if (examples) {
        const char *span=getenv("PORYGON_COACH_SPAN");
        if (!span || sscanf(span,"%u %u %u",&coach.start,&coach.budget,&coach.focused)!=3 || coach.focused>256 || !coach.budget ||
            model->consumed<coach.start || !load_examples(NULL,step,&coach.examples,examples)) goto end;
        unsigned found=0;
        for (int index=0;index<coach.examples.count && found<coach.focused;index++)
            if (coach.examples.rows[index].first) coach.opening[found++]=index;
        if (found!=coach.focused) goto end;
    }
    printf("-1 {\"type\":\"ready\",\"consumed\":%u,\"updates\":%u}\n", model->consumed, model->updates);
    fflush(stdout);
    while (fgets(line, sizeof(line), stdin)) {
        int index, count, limit;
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
        if (sscanf(line,"pick %d %d %d",&index,&count,&limit)==3) {
            if (!searching || index<0 || index>=slots) break;
            Actor *actor=actors+index;
            if (!actor->rng || actor->pending<0 || count!=actor->pending || limit<0 || limit>=actor->count) break;
            Option *option=actor->options+limit;
            strcpy(actor->command,actor->commands[limit]);
            Decision *decision=actor->data.steps+actor->data.count;
            decision->pair=option->pair;
            decision->target[0]=option->left;
            decision->target[1]=option->right;
            decision->logp=option->logp;
            actor->count=0;
            continue;
        }
        if (sscanf(line, "begin %d %u", &index, &seed) == 2) {
            if (index < 0 || index >= slots || !seed || (actors[index].rng && !actors[index].done)) break;
            Actor *actor = actors + index;
            memset(actor, 0, offsetof(Actor, data) + offsetof(Trajectory, steps));
            raw_battle_state_init(&actor->state, 1);
            actor->pending = -1;
            actor->rng = actor->data.actor_seed = seed;
            printf("%d {\"type\":\"ready\"}\n", index);
        } else if (sscanf(line,"continuation %d %u",&index,&seed)==2) {
            if (index<0 || index>=slots || !seed || actors[index].pending>=0 || !actors[index].rng || actors[index].done) break;
            actors[index].rng=seed;
        } else if (sscanf(line, "update %d %d", &count, &limit) == 2) {
            Trajectory *batch[LANES];
            if (searching || temperature != 1 || count < 1 || count > slots || limit < 1) break;
            for (index = 0; index < slots; index++) {
                if (index < count && !actors[index].done) goto end;
                if (index >= count && actors[index].rng) goto end;
                batch[index] = &actors[index].data;
            }
            double start = wall_time(), kl = 0, gpu = device_seconds();
            unsigned before = model->consumed;
            if (!batch_update(buffers, model, batch, count, limit, &kl, examples ? &coach : NULL)) {
                fprintf(stderr, "batch rejected kl %.9g\n", kl);
                break;
            }
            printf("-1 {\"type\":\"update\",\"accepted\":%u,\"consumed\":%u,\"updates\":%u,"
                   "\"imitation_weight\":%.8g,\"kl\":%.12g,\"seconds\":%.9f,\"gpu\":%.9f}\n", model->consumed - before,
                   model->consumed, model->updates, coach.weight, kl, wall_time() - start, device_seconds() - gpu);
            for (index = 0; index < count; index++) actors[index].rng = actors[index].done = 0;
        } else if (!strncmp(line, "save ", 5)) {
            if (searching || !device_sync(model) || !save_trial(model, line + 5, id->contract)) break;
            puts("-1 {\"type\":\"saved\"}");
        } else if (line[0] >= '0' && line[0] < '0' + slots && line[1] == ' ') {
            index = line[0] - '0';
            if (!process(model, actors + index, step, index, line + 2)) break;
        } else break;
        fflush(stdout);
    }
end:
    release_batch(buffers);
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
