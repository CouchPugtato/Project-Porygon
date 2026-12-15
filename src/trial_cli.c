#include "trial_store.h"
#include "observation_builder.h"
#include "runtime_protocol.h"
#include "id_tables.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

static int agent(const Trial *model, Trajectory *t, unsigned seed, const char *output) {
    RawBattleState state;
    raw_battle_state_init(&state, 1);
    float hidden[MEMORY] = {0};
    char line[32768], json[1024], command[256];
    int pending = -1, terminal = 0;
    double kernel_seconds = 0;
    Step *s = calloc(1, sizeof(Step));
    if (!s || !seed)
        return 0;
    t->actor_seed = seed;
    runtime_emit_ready_json(json, sizeof(json));
    puts(json);
    fflush(stdout);
    while (fgets(line, sizeof(line), stdin)) {
        RuntimeMessage msg;
        if (!strchr(line, '\n') || !runtime_message_parse(&msg, line))
            break;
        if (msg.type == RUNTIME_MSG_BATTLE_START && !*t->battle && msg.is_doubles) {
            memcpy(t->battle, msg.battle_id, sizeof(t->battle));
            continue;
        }
        if (!*t->battle || strcmp(t->battle, msg.battle_id))
            break;
        if (msg.type == RUNTIME_MSG_DECISION) {
            if (pending < 0 || msg.accepted != 1 || msg.request_id != pending || strcmp(command, msg.command))
                break;
            pending = -1;
            t->count++;
            continue;
        }
        if (pending >= 0)
            break;
        if (msg.type == RUNTIME_MSG_BATTLE_END && terminal) {
            if (strcmp(output, "-") && !save_trajectory(t, output))
                break;
            printf("{\"type\":\"episode_complete\",\"policy_tag\":\"entity_trial_v1\",\"decisions\":%d,"
                   "\"kernel_seconds\":%.6f}\n",
                   t->count, kernel_seconds);
            fflush(stdout);
            free(s);
            return 1;
        }
        if (terminal)
            break;
        if (msg.type == RUNTIME_MSG_EVENT) {
            raw_battle_state_update_from_event_line(&state, msg.line);
        } else if (msg.type == RUNTIME_MSG_REQUEST) {
            if (t->count >= MAX_STEPS || strlen(msg.payload) >= sizeof(msg.payload) - 1)
                break;
            Decision *d = &t->steps[t->count];
            ActionMask mask;
            if (!parse_request_payload(&d->request, msg.payload, msg.request_id, 1) ||
                d->request.team_preview || d->request.wait ||
                !raw_battle_state_update_from_request(&state, &d->request) ||
                !build_action_mask_from_request(&mask, &d->request))
                break;
            observation_from_raw_state(&d->obs, &state, &d->request, &mask);
            clock_t start = clock();
            if (!trial_forward(model, d, hidden, s) ||
                !select_turn(&s->policy, d, &seed, command, sizeof(command)))
                break;
            kernel_seconds += (double)(clock() - start) / CLOCKS_PER_SEC;
            memcpy(hidden, s->hidden, sizeof(hidden));
            pending = msg.request_id;
            runtime_emit_action_json(json, sizeof(json), t->battle, pending,
                                     s->policy.slots[0] ? d->pair / 14 : -1,
                                     s->policy.slots[1] ? 14 + d->pair % 14 : -1, command);
            puts(json);
            fflush(stdout);
        } else if (msg.type == RUNTIME_MSG_TERMINAL && t->count > 0) {
            if (!strcmp(msg.result, "win"))
                t->reward = 1;
            else if (!strcmp(msg.result, "loss"))
                t->reward = -1;
            else if (strcmp(msg.result, "draw"))
                break;
            if (t->reward != msg.reward)
                break;
            terminal = 1;
        } else
            break;
    }
    fprintf(stderr, "invalid trial transition at decision %d pending %d\n", t->count, pending);
    free(s);
    return 0;
}

int main(int argc, char **argv) {
    Trial m = {0};
    Identity id;
    int ok = 0;
    if (argc != 6 || !id_tables_init())
        return 1;
    if (*species_name_from_id(OBS_NUM_SPECIES) || *move_name_from_id(OBS_NUM_MOVES) ||
        *ability_name_from_id(OBS_NUM_ABILITIES) || *item_name_from_id(OBS_NUM_ITEMS))
        return 1;
    if (!strcmp(argv[1], "init")) {
        int family = !strcmp(argv[2], "entity") ? ENTITY_GRU : !strcmp(argv[2], "flat") ? FLAT_GRU : 0;
        if (!trial_create(&m, family, strtoul(argv[3], NULL, 10), 1))
            return 1;
        size_t bound = 5 * m.bytes + WINDOW * sizeof(Step) + MAX_STEPS * sizeof(Policy) + sizeof(Trajectory);
        printf("{\"parameters\":%zu,\"allocation_bound_bytes\":%zu}\n", m.bytes / sizeof(float), bound);
        ok = save_trial(&m, argv[4], argv[5]);
    } else {
        int train = !strcmp(argv[1], "update");
        if (!load_trial(&m, argv[2], &id, train))
            return 1;
        Trajectory *t = calloc(1, sizeof(*t));
        if (!t)
            return 1;
        t->policy = id;
        if (!strcmp(argv[1], "agent")) {
            if (strcmp(id.contract, argv[5]) == 0)
                ok = agent(&m, t, strtoul(argv[3], NULL, 10), argv[4]);
        } else if (train && load_trajectory(t, argv[3], &id)) {
            int limit = atoi(argv[5]), n = limit < t->count ? limit : t->count;
            double kl = 0;
            clock_t start = clock();
            ok = trial_update(&m, t->steps, t->count, n, t->reward, &kl);
            double seconds = (double)(clock() - start) / CLOCKS_PER_SEC;
            ok = ok && save_trial(&m, argv[4], id.contract);
            if (ok) {
                double mse = 0, after_mse = 0, entropy = 0, log_change = 0;
                Step *step = calloc(1, sizeof(Step));
                float hidden[MEMORY] = {0};
                if (!step) return 1;
                for (int i = 0; i < t->count; i++) {
                    double error = t->steps[i].value - t->reward;
                    mse += error * error;
                    if (!trial_forward(&m, t->steps + i, hidden, step)) return 1;
                    memcpy(hidden, step->hidden, sizeof(hidden));
                    error = step->policy.value - t->reward;
                    after_mse += error * error;
                    entropy += step->policy.entropy;
                    log_change += likelihood(&step->policy, t->steps + i) - t->steps[i].logp;
                }
                free(step);
                printf("{\"consumed\":%u,\"updates\":%u,\"accepted\":%d,\"episode\":%d,\"kl\":%.10g,\"kernel_"
                       "seconds\":%.6f,\"behavior_terminal_mse\":%.8g,\"updated_terminal_mse\":%.8g,"
                       "\"updated_entropy\":%.8g,\"mean_log_probability_change\":%.8g}\n",
                       m.consumed, m.updates, n, t->count, kl, seconds, mse / t->count,
                       after_mse / t->count, entropy / t->count, log_change / t->count);
            } else
                fprintf(stderr, "update rejected kl %.8g\n", kl);
        }
        free(t);
    }
    trial_free(&m);
    return ok ? 0 : 1;
}
