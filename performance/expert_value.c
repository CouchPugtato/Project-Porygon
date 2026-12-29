#include "trial_store.h"
#include "observation_builder.h"
#include "runtime_protocol.h"
#include "id_tables.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

enum { MAX_BATCH = 32 };

static int read_view(Decision *decision, RawBattleState *state) {
    raw_battle_state_init(state, 1);
    memset(decision, 0, sizeof(*decision));
    char line[65536];
    RuntimeMessage message;
    while (fgets(line, sizeof(line), stdin)) {
        if (!strchr(line, '\n') || !runtime_message_parse(&message, line)) return 0;
        if (message.type == RUNTIME_MSG_EVENT) {
            raw_battle_state_update_from_event_line(state, message.line);
            continue;
        }
        ActionMask mask;
        if (message.type != RUNTIME_MSG_REQUEST || strlen(message.payload) >= sizeof(message.payload) - 1 ||
            !parse_request_payload(&decision->request, message.payload, message.request_id, 1) ||
            decision->request.team_preview || decision->request.wait ||
            !raw_battle_state_update_from_request(state, &decision->request) ||
            !build_action_mask_from_request(&mask, &decision->request)) return 0;
        observation_from_raw_state(&decision->obs, state, &decision->request, &mask);
        return 1;
    }
    return 0;
}

static int serve(const Trial *model, int threads, Step *steps, Decision *decisions, RawBattleState *state) {
    char header[64];
    double values[MAX_BATCH];
    while (fgets(header, sizeof(header), stdin)) {
        int count;
        char extra;
        if (sscanf(header, "%d %c", &count, &extra) != 1 || count < 1 || count > MAX_BATCH) return 0;
        for (int index = 0; index < count; index++)
            if (!read_view(&decisions[index], state)) return 0;
        int valid = 1;
        #pragma omp parallel for num_threads(threads) schedule(static) reduction(&:valid)
        for (int index = 0; index < count; index++) {
            const float empty[MEMORY] = {0};
            valid &= trial_forward(model, &decisions[index], empty, &steps[index]);
            values[index] = (1 + steps[index].policy.value) * 0.5;
            valid &= values[index] >= 0 && values[index] <= 1;
        }
        if (!valid) return 0;
        for (int index = 0; index < count; index++) printf("%s%.12g", index ? "," : "[", values[index]);
        puts("]");
        if (fflush(stdout)) return 0;
    }
    return !ferror(stdin);
}

int main(int argc, char **argv) {
    if (argc != 4 || !id_tables_init()) return 1;
    char *end;
    long threads = strtol(argv[3], &end, 10);
    if (*end || threads < 1 || threads > 4) return 1;
    Trial model = {0};
    Identity identity;
    RawBattleState *state = calloc(1, sizeof(*state));
    Decision *decisions = calloc(MAX_BATCH, sizeof(*decisions));
    Step *steps = calloc(MAX_BATCH, sizeof(*steps));
    int valid = state && decisions && steps && load_trial(&model, argv[1], &identity, 0) &&
        !strcmp(identity.contract, argv[2]) && model.family == ENTITY_GRU &&
        serve(&model, (int)threads, steps, decisions, state);
    free(state);
    free(decisions);
    free(steps);
    trial_free(&model);
    return valid ? 0 : 1;
}
