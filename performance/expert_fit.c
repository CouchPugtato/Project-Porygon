#include "teacher_replay.h"
#include "value_observation.h"
#include "id_tables.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

enum { TRAIN, VALIDATION, HOLDOUT, SPLITS, BATCH_SIZE = 32, BINS = 10 };
typedef enum { POLICY_FIT, PREFERENCE_FIT, VALUE_FIT, OUTCOME_FIT } Objective;

typedef struct {
    int split, pair, target[2], simulated;
    double probability, weight, outcome, continuation, gain;
} Label;

typedef struct {
    int count, ranked, preferred, verified;
    double nll, preference, regret, brier, continuationError, probability;

    double error[BINS];
} Metrics;

static int load_labels(const char *fileName, Dataset *data, Label *labels, Step *step) {
    FILE *file = fopen(fileName, "rb");
    if (!file) return 0;
    static const Decoder empty;
    const float hidden[MEMORY] = {0};
    int counts[SPLITS] = {0};
    for (int index = 0; index < data->count; index++) {
        Label *label = &labels[index];
        Decision *decision = &data->rows[index].decision;
        int row, first, second;
        char command[256];
        if (!data->rows[index].first || fscanf(file, "%d %d %d %lf %lf %lf %lf %lf %d %d %255[^\r\n]",
            &row, &label->split, &label->simulated, &label->probability, &label->weight, &label->outcome,
            &label->continuation, &label->gain, &first, &second, command) != 11 ||
            row != index || label->split < TRAIN || label->split >= SPLITS ||
            (label->simulated != 0 && label->simulated != 1) ||
            !(label->probability >= 0 && label->probability <= 1 && label->weight > 0 && label->weight <= 1 &&
              label->outcome >= 0 && label->outcome <= 1 && label->continuation >= 0 && label->continuation <= 1 &&
              fabs(label->gain) <= 1) || !decode(&empty, hidden, decision, &step->policy)) goto invalid;
        int pair = decision->pair, left = decision->target[0], right = decision->target[1];
        if (!match_command(decision, &step->policy, first, second, command)) goto invalid;
        label->pair = decision->pair;
        memcpy(label->target, decision->target, sizeof(label->target));
        if (label->pair == pair && label->target[0] == left && label->target[1] == right) goto invalid;
        decision->pair = pair;
        decision->target[0] = left;
        decision->target[1] = right;
        counts[label->split]++;
    }
    char extra;
    if (fscanf(file, " %c", &extra) != EOF || ferror(file)) goto invalid;
    fclose(file);
    return counts[TRAIN] && counts[VALIDATION] && counts[HOLDOUT];
invalid:
    fclose(file);
    return 0;
}

static int load_outcomes(const char *views, const char *results, Dataset *data, Label **labels) {
    FILE *input = fopen(views, "rb"), *outcomes = fopen(results, "rb");
    RawBattleState *state = calloc(1, sizeof(*state));
    int counts[SPLITS] = {0};
    int valid = 0;
    if (!input || !outcomes || !state || fscanf(outcomes, "%d", &data->count) != 1 ||
        data->count < 3 || data->count > 100000) goto done;
    data->rows = calloc(data->count, sizeof(Example));
    *labels = calloc(data->count, sizeof(Label));
    if (!data->rows || !*labels) goto done;
    for (int index = 0; index < data->count; index++) {
        Label *label = &(*labels)[index];
        int position;
        if (fscanf(outcomes, "%d%d%lf", &position, &label->split, &label->outcome) != 3 ||
            position != index || label->split < TRAIN || label->split > HOLDOUT ||
            !(label->outcome == 0 || label->outcome == 0.5 || label->outcome == 1) ||
            !read_view(input, &data->rows[index].decision, state)) goto done;
        counts[label->split]++;
    }
    char extra;
    valid = counts[TRAIN] && counts[VALIDATION] && counts[HOLDOUT] && fgetc(input) == EOF &&
        fscanf(outcomes, " %c", &extra) == EOF && !ferror(input) && !ferror(outcomes);
done:
    if (input) fclose(input);
    if (outcomes) fclose(outcomes);
    free(state);
    return valid;
}

static double softplus(double score) {
    return fmax(score, 0) + log1p(exp(-fabs(score)));
}

static int example(Trial *model, Step *step, Decision *played, Decision *alternative,
                   const Label *label, Objective objective, Metrics *metrics, int train) {
    const float empty[MEMORY] = {0};
    if (!trial_forward(model, played, empty, step)) return 0;
    const double value = (1 + step->policy.value) * 0.5;
    if (!isfinite(value)) return 0;
    if (objective == OUTCOME_FIT) {
        const double error = value - label->outcome;
        if (train) {
            float gradient[MEMORY] = {0};
            trial_backward(model, step, played, gradient, 0, 0, error);
        } else {
            metrics->count++;
            metrics->brier += error * error;
            metrics->error[(int)fmin(BINS - 1, value * BINS)] += error;
        }
        return 1;
    }
    *alternative = *played;
    alternative->pair = label->pair;
    memcpy(alternative->target, label->target, sizeof(alternative->target));
    const double incumbent = likelihood(&step->policy, played);
    const double challenger = likelihood(&step->policy, alternative);
    if (!isfinite(incumbent) || !isfinite(challenger)) return 0;
    const double difference = challenger - incumbent;
    const double probability = exp(-softplus(-difference));
    const double target = label->probability;
    if (!train) {
        metrics->count++;
        metrics->nll -= (1 - target) * incumbent + target * challenger;
        metrics->probability += exp(target > 0.5 ? challenger : incumbent);
        metrics->brier += (value - label->outcome) * (value - label->outcome);
        int bin = (int)fmin(BINS - 1, value * BINS);
        metrics->error[bin] += value - label->outcome;
        if (label->simulated) {
            metrics->verified++;
            metrics->preference += softplus(difference) - target * difference;
            metrics->continuationError += (value - label->continuation) * (value - label->continuation);
            metrics->regret += fmax(0, difference > 0 ? -label->gain : label->gain);
            if (fabs(label->gain) >= 0.05) {
                metrics->ranked++;
                metrics->preferred += (difference > 0) == (label->gain > 0);
            }
        }
        return 1;
    }
    float gradient[MEMORY] = {0};
    if (objective == VALUE_FIT) {
        const double goal = label->simulated ? (label->outcome + label->continuation) / 2 : label->outcome;
        trial_backward(model, step, played, gradient, 0, 0, value - goal);
    } else {
        const double first = objective == POLICY_FIT ? target - 1 : target - probability;
        const double second = objective == POLICY_FIT ? -target : probability - target;
        trial_backward(model, step, played, gradient, first * label->weight, 0, 0);
        memset(gradient, 0, sizeof(gradient));
        trial_backward(model, step, alternative, gradient, second * label->weight, 0, 0);
    }
    return 1;
}

static double report(const Metrics *metrics, Objective objective, int epoch, const char *split) {
    double count = metrics->count, calibration = 0;
    for (int bin = 0; bin < BINS; bin++) calibration += fabs(metrics->error[bin]);
    if (objective == OUTCOME_FIT) {
        printf("{\"epoch\":%d,\"split\":\"%s\",\"count\":%d,\"brier\":%.10g,\"calibration_error\":%.10g}\n",
            epoch, split, metrics->count, metrics->brier / count, calibration / count);
        fflush(stdout);
        return metrics->brier / count;
    }
    printf("{\"epoch\":%d,\"split\":\"%s\",\"count\":%d,\"nll\":%.10g,\"preference_loss\":%.10g,"
           "\"preferred_probability\":%.10g,\"ranked\":%d,\"correct\":%d,\"verified\":%d,\"regret\":%.10g,"
           "\"brier\":%.10g,\"calibration_error\":%.10g,\"continuation_mse\":%.10g}\n",
           epoch, split, metrics->count, metrics->nll / count, metrics->preference / fmax(1, metrics->verified),
           metrics->probability / count, metrics->ranked, metrics->preferred, metrics->verified,
           metrics->regret / fmax(1, metrics->verified), metrics->brier / count, calibration / count,
           metrics->continuationError / fmax(1, metrics->verified));
    fflush(stdout);
    if (objective == VALUE_FIT) return metrics->brier / count;
    if (objective == POLICY_FIT) return metrics->nll / count;
    return metrics->preference / fmax(1, metrics->verified);
}

static int run(Trial *model, Dataset *data, Label *labels, Step *step, Decision *alternative,
               Objective objective, int epochs, unsigned seed, const char *output, const char *contract) {
    int *order = malloc(sizeof(int) * data->count);
    if (!order) return 0;
    int training = 0, best = 0, success = 0;
    double minimum = INFINITY;
    for (int index = 0; index < data->count; index++)
        if (labels[index].split == TRAIN && (objective != PREFERENCE_FIT || labels[index].simulated))
            order[training++] = index;
    if (!training) goto done;
    memset(model->first, 0, model->bytes);
    memset(model->second, 0, model->bytes);
    model->updates = 0;
    model->consumed = 0;
    model->seed = seed;
    for (int epoch = 0; epoch <= epochs; epoch++) {
        if (epoch) {
            for (int remaining = training; remaining > 1; remaining--) {
                int swap = trial_random(&seed) % remaining;
                int saved = order[swap];
                order[swap] = order[remaining - 1];
                order[remaining - 1] = saved;
            }
            int batch = 0;
            for (int offset = 0; offset < training; offset++) {
                int index = order[offset];
                if (!example(model, step, &data->rows[index].decision, alternative, &labels[index],
                    objective, NULL, 1)) goto done;
                if (++batch == BATCH_SIZE || offset + 1 == training) {
                    if (!trial_adam(model, 0.00003f, batch)) goto done;
                    model->consumed += batch;
                    batch = 0;
                }
            }
        }
        Metrics metrics[SPLITS] = {0};
        for (int index = 0; index < data->count; index++) {
            int split = labels[index].split;
            if (split == HOLDOUT && epoch) continue;
            if (!example(model, step, &data->rows[index].decision, alternative, &labels[index],
                objective, &metrics[split], 0)) goto done;
        }
        report(&metrics[TRAIN], objective, epoch, "train");
        if (!epoch) report(&metrics[HOLDOUT], objective, epoch, "parent");
        if (objective == PREFERENCE_FIT && !metrics[VALIDATION].verified) goto done;
        double loss = report(&metrics[VALIDATION], objective, epoch, "validation");
        if (!isfinite(loss)) goto done;
        if (loss < minimum) {
            if (!save_trial(model, output, contract)) goto done;
            best = epoch;
            minimum = loss;
        }
        if (epoch - best >= 3) break;
    }
    trial_free(model);
    Identity identity;
    if (!load_trial(model, output, &identity, 0) || strcmp(identity.contract, contract)) goto done;
    Metrics holdout = {0};
    for (int index = 0; index < data->count; index++)
        if (labels[index].split == HOLDOUT && !example(model, step, &data->rows[index].decision,
            alternative, &labels[index], objective, &holdout, 0)) goto done;
    report(&holdout, objective, best, "holdout");
    success = 1;
done:
    free(order);
    return success;
}

int main(int argc, char **argv) {
    if (argc != 10 || strlen(argv[6]) != 64 || !id_tables_init()) return 1;
    Objective objective;
    if (!strcmp(argv[7], "policy")) objective = POLICY_FIT;
    else if (!strcmp(argv[7], "preference")) objective = PREFERENCE_FIT;
    else if (!strcmp(argv[7], "value")) objective = VALUE_FIT;
    else if (!strcmp(argv[7], "outcome")) objective = OUTCOME_FIT;
    else return 1;
    char *end;
    unsigned seed = strtoul(argv[8], &end, 10);
    if (!seed || *end) return 1;
    long epochs = strtol(argv[9], &end, 10);
    if (*end || epochs < 1 || epochs > 100) return 1;
    FILE *existing = fopen(argv[5], "rb");
    if (existing) {
        fclose(existing);
        fprintf(stderr, "output checkpoint already exists\n");
        return 1;
    }
    Trial model = {0};
    Identity identity;
    Step *step = calloc(1, sizeof(*step));
    Decision *alternative = calloc(1, sizeof(*alternative));
    Dataset data = {0};
    Label *labels = NULL;
    int success = 0;
    if (!step || !alternative || !load_trial(&model, argv[1], &identity, 1) ||
        strcmp(identity.contract, argv[2]) || model.family != ENTITY_GRU) {
        fprintf(stderr, "invalid entity parent\n");
        goto done;
    }
    if (objective == OUTCOME_FIT) {
        if (!load_outcomes(argv[3], argv[4], &data, &labels)) {
            fprintf(stderr, "invalid outcome data or splits\n");
            goto done;
        }
    } else {
        if (!load_examples(NULL, step, &data, argv[3])) goto done;
        labels = calloc(data.count, sizeof(*labels));
        if (!labels || !load_labels(argv[4], &data, labels, step)) {
            fprintf(stderr, "invalid expert labels or splits\n");
            goto done;
        }
    }
    success = run(&model, &data, labels, step, alternative, objective, (int)epochs, seed, argv[5], argv[6]);
    if (!success) fprintf(stderr, "expert fit failed\n");
done:
    trial_free(&model);
    free(labels);
    free(alternative);
    free(step);
    free(data.rows);
    return success ? 0 : 1;
}
