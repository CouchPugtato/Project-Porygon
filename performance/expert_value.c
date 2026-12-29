#include "value_observation.h"
#include "id_tables.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

enum { MAX_BATCH = 32 };

static int serve(const Trial *model, int threads, Step *steps, Decision *decisions, RawBattleState *state) {
    char header[64];
    double values[MAX_BATCH];
    while (fgets(header, sizeof(header), stdin)) {
        int count;
        char extra;
        if (sscanf(header, "%d %c", &count, &extra) != 1 || count < 1 || count > MAX_BATCH) return 0;
        for (int index = 0; index < count; index++)
            if (!read_view(stdin, &decisions[index], state)) return 0;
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
