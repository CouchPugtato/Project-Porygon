#pragma once
#include "trial_policy.h"
#include <math.h>

// return the log partition for each conditional target distribution
static double rescale(double *logp, int count, double temperature) {
    int best = -1;
    for (int i = 0; i < count; i++)
        if (isfinite(logp[i]) && (best < 0 || logp[i] > logp[best])) best = i;
    if (best < 0) return -INFINITY;
    double peak = logp[best];
    if (temperature == 0) {
        for (int i = 0; i < count; i++) logp[i] = i == best ? 0 : -INFINITY;
        return peak;
    }
    double sum = 0;
    for (int i = 0; i < count; i++) sum += exp((logp[i] - peak) / temperature);
    double z = peak / temperature + log(sum);
    for (int i = 0; i < count; i++) logp[i] = logp[i] / temperature - z;
    return z;
}

static double turn_entropy(const double *logp, int count) {
    double entropy = 0;
    for (int i = 0; i < count; i++)
        if (isfinite(logp[i])) entropy -= exp(logp[i]) * logp[i];
    return entropy;
}

// temper the complete turn before marginalizing targets
static int temper_turn(Policy *p, double temperature) {
    if (temperature == 1) return 1;
    if (!(temperature == 0 || temperature == 0.25 || temperature == 0.5 || temperature == 0.75))
        return 0;
    for (int i = 0; i < PAIRS; i++) {
        if (!isfinite(p->pairs.logp[i])) continue;
        if (temperature) p->pairs.logp[i] /= temperature;
        for (int s = 0; s < 2; s++)
            if (p->conditional[i].mask[s])
                p->pairs.logp[i] += rescale(p->conditional[i].logp[s], 4, temperature);
    }
    if (!isfinite(rescale(p->pairs.logp, PAIRS, temperature ? 1 : 0))) return 0;
    p->entropy = p->pairs.entropy = turn_entropy(p->pairs.logp,PAIRS);
    for (int i = 0; i < PAIRS; i++)
        for (int s = 0; s < 2; s++) {
            if (!p->conditional[i].mask[s]) continue;
            double h = turn_entropy(p->conditional[i].logp[s],4);
            p->conditional[i].entropy[s] = h;
            p->entropy += exp(p->pairs.logp[i]) * h;
        }
    return isfinite(p->entropy);
}
