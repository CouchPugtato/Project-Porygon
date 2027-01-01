#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

enum { inputs = 23, hidden = 12, capacity = 256, stride = inputs + 2, parameters = hidden * stride };

typedef struct {
    double features[inputs];
    double target;
} Action;

static uint32_t state = 1430271;

static double random_fraction(void) {
    state = state * 1664525u + 1013904223u;
    return state / 4294967296.0;
}

static double update(double *model, const Action *actions, int count, double rate) {
    double activations[capacity][hidden], scores[capacity], highest = -INFINITY;
    for (int option = 0; option < count; option++) {
        double score = 0;
        for (int unit = 0; unit < hidden; unit++) {
            const double *weights = model + unit * stride;
            double activation = weights[inputs];
            for (int feature = 0; feature < inputs; feature++)
                activation += actions[option].features[feature] * weights[feature];
            activations[option][unit] = tanh(activation);
            score += activations[option][unit] * weights[inputs + 1];
        }
        scores[option] = score;
        if (score > highest) highest = score;
    }
    double normalizer = 0, loss = 0;
    for (int option = 0; option < count; option++) normalizer += exp(scores[option] - highest);
    double gradient[parameters] = {0};
    for (int option = 0; option < count; option++) {
        double log_probability = scores[option] - highest - log(normalizer);
        loss -= actions[option].target * log_probability;
        if (!rate) continue;
        const double error = exp(log_probability) - actions[option].target;
        for (int unit = 0; unit < hidden; unit++) {
            double *change = gradient + unit * stride;
            const double activation = activations[option][unit];
            const double delta = error * model[unit * stride + inputs + 1] * (1 - activation * activation);
            change[inputs + 1] += error * activation;
            change[inputs] += delta;
            for (int feature = 0; feature < inputs; feature++)
                change[feature] += delta * actions[option].features[feature];
        }
    }
    if (rate) for (int index = 0; index < parameters; index++)
        model[index] -= rate * (gradient[index] + 0.0003 * model[index]);
    return loss;
}

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    FILE *dataset = fopen(argv[1], "rb");
    if (!dataset) return 1;
    double model[parameters], best[parameters], best_loss = INFINITY;
    for (int index = 0; index < parameters; index++) model[index] = (random_fraction() - 0.5) * 0.4;
    int selected = 0;
    for (int epoch = 1; epoch <= 24 && epoch - selected <= 5; epoch++) {
        rewind(dataset);
        double validation = 0;
        int training = 0, held = 0;
        double header[3];
        size_t bytes;
        while ((bytes = fread(header, 1, sizeof header, dataset)) != 0) {
            if (bytes != sizeof header) return 2;
            if (!(header[0] == 0 || header[0] == 1) || !(header[1] >= 1 && header[1] <= capacity) ||
                header[1] != floor(header[1]) || !(header[2] > 0 && header[2] <= 1.000001)) return 2;
            const int count = (int)header[1];
            Action actions[capacity];
            if (fread(actions, sizeof(Action), count, dataset) != (size_t)count) return 2;
            double mass = 0;
            for (int option = 0; option < count; option++) {
                if (!(actions[option].target >= 0)) return 2;
                for (int feature = 0; feature < inputs; feature++)
                    if (!isfinite(actions[option].features[feature])) return 2;
                mass += actions[option].target;
            }
            if (fabs(mass - 1) > 1e-6) return 2;
            if (header[0]) {
                validation += update(model, actions, count, 0) * header[2];
                held++;
            } else {
                if (held) return 2;
                update(model, actions, count, 0.05 * header[2] / sqrt(epoch));
                training++;
            }
        }
        if (ferror(dataset) || !feof(dataset) || !held || !training || !isfinite(validation)) return 2;
        if (validation < best_loss) {
            best_loss = validation;
            selected = epoch;
            for (int index = 0; index < parameters; index++) best[index] = model[index];
        }
    }
    fclose(dataset);
    printf("{\"epoch\":%d,\"weights\":[", selected);
    for (int index = 0; index < parameters; index++) printf("%s%.17g", index ? "," : "", best[index]);
    puts("]}");
    return 0;
}
