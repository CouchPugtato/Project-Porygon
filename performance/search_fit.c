#include "search_targets.h"
#include "teacher_replay.h"
#include "value_observation.h"
#include "id_tables.h"
#include <math.h>
#include <stdlib.h>

enum { TRAIN, VALIDATION, HOLDOUT, SPLITS, BATCH_SIZE = 32 };
static const double temperature = 0.06;
static const double value_weight = 0.05;

typedef struct {
    int pair, targets[2];
} Choice;

typedef struct {
    Decision decision;
    int battle, turn, count, split;
    double outcome, scores[SEARCH_LIMIT], prior[SEARCH_LIMIT];
    int initialized;
    Choice choices[SEARCH_LIMIT];
} Position;

typedef struct {
    int count, correct;
    double loss, regret, mass, brier;
} Metrics;

static int read_position(FILE *input, Position *position, RawBattleState *state, Step *step) {
    static const Decoder empty;
    const float hidden[MEMORY] = {0};
    Decision *decision = &position->decision;
    char line[512], extra;
    if (!fgets(line, sizeof(line), input) ||
        sscanf(line, "%d%d%d%lf %c", &position->battle, &position->turn,
               &position->count, &position->outcome, &extra) != 4 ||
        position->battle < 0 || position->turn < 1 || position->count < 2 || position->count > SEARCH_LIMIT ||
        !(position->outcome == 0 || position->outcome == 0.5 || position->outcome == 1) ||
        !read_view(input, decision, state) || !decode(&empty, hidden, decision, &step->policy)) return 0;
    int group = (position->battle / 2) % 6;
    position->split = group == 0 ? HOLDOUT : group == 1 ? VALIDATION : TRAIN;
    for (int index = 0; index < position->count; index++) {
        int first, second;
        double score;
        char command[256];
        if (!fgets(line, sizeof(line), input) || !strchr(line, '\n') ||
            sscanf(line, "%d%d%lf %255[^\r\n]%c", &first, &second, &score, command, &extra) != 5 ||
            (extra != '\r' && extra != '\n') || !(score >= 0 && score <= 1) ||
            second < -1 || second >= 14 ||
            !match_command(decision, &step->policy, first, second < 0 ? -1 : second + 14, command)) return 0;
        Choice choice = {decision->pair, {decision->target[0], decision->target[1]}};
        for (int previous = 0; previous < index; previous++) {
            Choice other = position->choices[previous];
            if (choice.pair == other.pair && choice.targets[0] == other.targets[0] &&
                choice.targets[1] == other.targets[1]) return 0;
        }
        position->choices[index] = choice;
        position->scores[index] = score;
    }
    return 1;
}

static int load_positions(FILE *input, Position *positions, int count, Step *step) {
    RawBattleState *state = malloc(sizeof(*state));
    if (!state) return 0;
    int splits[SPLITS] = {0};
    for (int index = 0; index < count; index++) {
        Position *current = positions + index;
        Position *previous = index ? current - 1 : NULL;
        if (!read_position(input, current, state, step) ||
            (previous && (previous->battle > current->battle ||
             (previous->battle == current->battle &&
              (previous->turn >= current->turn || previous->outcome != current->outcome))))) {
            fprintf(stderr, "invalid search position %d\n", index);
            free(state);
            return 0;
        }
        splits[current->split]++;
    }
    free(state);
    return splits[TRAIN] && splits[VALIDATION] && splits[HOLDOUT] && fgetc(input) == EOF && !ferror(input);
}

static void select_choice(Decision *decision, Choice choice) {
    decision->pair = choice.pair;
    memcpy(decision->target, choice.targets, sizeof(choice.targets));
}

static int evaluate(Trial *model, Step *step, Position *position, Metrics *metrics, const char *stage) {
    const float empty[MEMORY] = {0};
    Decision *decision = &position->decision;
    if (!trial_forward(model, decision, empty, step)) return 0;
    double log_probabilities[SEARCH_LIMIT];
    for (int index = 0; index < position->count; index++) {
        select_choice(decision, position->choices[index]);
        log_probabilities[index] = likelihood(&step->policy, decision);
    }
    if (!position->initialized) {
        memcpy(position->prior, log_probabilities, position->count * sizeof(double));
        position->initialized = 1;
    }
    SearchLoss result;
    double error = (1 + step->policy.value) * 0.5 - position->outcome;
    if (!isfinite(error) || !search_loss(position->count, position->scores, log_probabilities,
                                        position->prior, temperature, &result)) return 0;
    if (metrics) {
        double regret = position->scores[result.preferred] - position->scores[result.chosen];
        metrics->count++;
        metrics->correct += regret == 0;
        metrics->regret += regret;
        metrics->loss += result.loss;
        metrics->brier += error * error;
        metrics->mass += result.mass;
        if (stage) printf("{\"stage\":\"%s\",\"battle\":%d,\"turn\":%d,\"chosen\":%d}\n",
                          stage, position->battle, position->turn, result.chosen);
        return 1;
    }
    float hidden_gradient[MEMORY] = {0};
    for (int index = 0; index < position->count; index++) {
        select_choice(decision, position->choices[index]);
        trial_readout_backward(model, step, decision, hidden_gradient, result.gradient[index],
                               0, index == 0 ? value_weight * error : 0);
    }
    trial_encoder_backward(model, step, hidden_gradient);
    return 1;
}

static double report(const Metrics *metrics, int epoch, const char *split) {
    double count = metrics->count;
    printf("{\"epoch\":%d,\"split\":\"%s\",\"positions\":%d,\"loss\":%.9g,\"accuracy\":%.9g,"
           "\"regret\":%.9g,\"mass\":%.9g,\"brier\":%.9g}\n",
           epoch, split, metrics->count, metrics->loss / count, metrics->correct / count,
           metrics->regret / count, metrics->mass / count, metrics->brier / count);
    fflush(stdout);
    return (metrics->loss + value_weight * metrics->brier) / count;
}

static int fit(Trial *model, Position *positions, int count, int *order, Step *step,
               int epochs, unsigned seed, const char *output, const char *contract) {
    int training = 0, best_epoch = 0;
    double minimum = INFINITY, minimum_mass = 0;
    for (int index = 0; index < count; index++)
        if (positions[index].split == TRAIN) order[training++] = index;
    for (int epoch = 0; epoch <= epochs; epoch++) {
        if (epoch == 1) {
            memset(model->first, 0, model->bytes);
            memset(model->second, 0, model->bytes);
            model->updates = model->consumed = 0;
            model->seed = seed;
        }
        if (epoch) {
            for (int remaining = training; remaining > 1; remaining--) {
                int offset = trial_random(&seed) % remaining;
                int saved = order[offset];
                order[offset] = order[remaining - 1];
                order[remaining - 1] = saved;
            }
            int batch = 0;
            for (int index = 0; index < training; index++) {
                if (!evaluate(model, step, positions + order[index], NULL, NULL)) return 0;
                if (++batch == BATCH_SIZE || index + 1 == training) {
                    if (!trial_adam(model, 0.00003f, batch)) return 0;
                    model->consumed += batch;
                    batch = 0;
                }
            }
        }
        Metrics metrics[SPLITS] = {0};
        for (int index = 0; index < count; index++) {
            int split = positions[index].split;
            if (split == HOLDOUT && epoch) continue;
            if (!evaluate(model, step, positions + index, &metrics[split],
                          split == HOLDOUT ? "parent" : NULL)) return 0;
        }
        if (!epoch) report(&metrics[HOLDOUT], epoch, "parent");
        report(&metrics[TRAIN], epoch, "train");
        double loss = report(&metrics[VALIDATION], epoch, "validation");
        if (!isfinite(loss)) return 0;
        double mass = metrics[VALIDATION].mass / metrics[VALIDATION].count;
        if (!epoch) minimum_mass = mass - 0.05;
        if (loss < minimum && mass >= minimum_mass) {
            if (!save_trial(model, output, contract)) return 0;
            best_epoch = epoch;
            minimum = loss;
        }
        if (epoch - best_epoch >= 3) break;
    }
    trial_free(model);
    Identity identity;
    if (!load_trial(model, output, &identity, 0) || strcmp(identity.contract, contract)) return 0;
    Metrics holdout = {0};
    for (int index = 0; index < count; index++)
        if (positions[index].split == HOLDOUT &&
            !evaluate(model, step, positions + index, &holdout, "selected")) return 0;
    return isfinite(report(&holdout, best_epoch, "holdout"));
}

int main(int argc, char **argv) {
    if (argc != 8 || strlen(argv[2]) != 64 || strlen(argv[5]) != 64 || !strcmp(argv[2], argv[5])) {
        fprintf(stderr, "usage: search_fit parent parent_contract positions output output_contract seed epochs\n");
        return 1;
    }
    char *end;
    unsigned seed = strtoul(argv[6], &end, 10);
    if (!seed || *end || argv[6][0] == '-') return 1;
    long epochs = strtol(argv[7], &end, 10);
    if (*end || epochs < 1 || epochs > 100 || !id_tables_init()) return 1;
    FILE *existing = fopen(argv[4], "rb");
    if (existing) {
        fclose(existing);
        fprintf(stderr, "output checkpoint already exists\n");
        return 1;
    }

    Trial model = {0};
    Identity identity;
    Step *step = calloc(1, sizeof(*step));
    FILE *input = fopen(argv[3], "rb");
    int count, success = 0;
    Position *positions = NULL;
    int *order = NULL;
    char header[64], extra;
    if (!step || !input || !fgets(header, sizeof(header), input) ||
        sscanf(header, "search_v1 %d %c", &count, &extra) != 1 || count < 3 || count > 100000 ||
        !load_trial(&model, argv[1], &identity, 1) || strcmp(identity.contract, argv[2]) ||
        model.family != ENTITY_GRU) goto done;
    positions = calloc(count, sizeof(*positions));
    order = malloc(count * sizeof(*order));
    if (!positions || !order || !load_positions(input, positions, count, step)) goto done;
    success = fit(&model, positions, count, order, step, (int)epochs, seed, argv[4], argv[5]);
done:
    if (!success) fprintf(stderr, "search fit failed\n");
    if (input) fclose(input);
    free(order);
    free(positions);
    free(step);
    trial_free(&model);
    return success ? 0 : 1;
}
