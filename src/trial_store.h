#pragma once
#include "trial_model.h"

typedef struct {
    unsigned family, seed, updates, consumed;
    uint64_t fingerprint;
    char contract[65];
} Identity;

typedef struct {
    Identity policy;
    int count, reward;
    unsigned actor_seed;
    char battle[192];
    Decision steps[MAX_STEPS];
} Trajectory;

int save_trial(const Trial *m, const char *path, const char *contract);
int load_trial(Trial *m, const char *path, Identity *id, int training);
int save_trajectory(const Trajectory *t, const char *path);
int load_trajectory(Trajectory *t, const char *path, const Identity *expected);
