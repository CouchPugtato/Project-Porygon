#pragma once
#include "trial_policy.h"

enum { FLAT_GRU = 1, ENTITY_GRU = 2, GATES = 3 * MEMORY };

typedef struct {
    float encode[OBS_POKEMON_FEATURES][EMBED], bias[EMBED], decode[EMBED][OBS_POKEMON_FEATURES];
} FlatEncoder;

typedef struct {
    Decoder decoder;
    float recurrent[MEMORY][2 * MEMORY], candidate[MEMORY][MEMORY], bias[GATES];
    float input[];
} Weights;

typedef struct {
    int family, inputs;
    size_t bytes;
    Weights *w, *grad, *first, *second;
    unsigned seed, updates, consumed;
} Trial;

typedef struct {
    union {
        EncoderTape entity;
        struct {
            float raw[OBSERVATION_FLAT_SIZE], embedding[12][EMBED];
        } flat;
    } tape;
    float x[OBSERVATION_FLAT_SIZE], previous[MEMORY], gates[GATES], reset[MEMORY], hidden[MEMORY];
    Policy policy;
} Step;

void *representation(Weights *w, int inputs);
int trial_create(Trial *m, int family, unsigned seed, int training);
int trial_allocate(Trial *m, int family, unsigned seed, int training);
void trial_free(Trial *m);
int trial_forward(const Trial *m, const Decision *d, const float *previous, Step *step);
void trial_backward(Trial *m, const Step *step, const Decision *d, float *dh, double dl, double de,
                    double dv);
int trial_adam(Trial *m, float rate, int count);
int trial_update(Trial *m, const Decision *data, int count, int accepted, double reward, double *kl);
