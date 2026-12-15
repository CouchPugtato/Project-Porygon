#pragma once
#include "entity_encoder.h"
#include "target_context.h"

enum { PAIRS = 196, LOCAL = 196, TARGET = 224, VALUE = 256, OUTPUTS = 257, WINDOW = 16, MAX_STEPS = 256 };

typedef struct {
    float weights[MEMORY][OUTPUTS], bias[OUTPUTS], context[TARGET_CONTEXT_PARAMETER_COUNT];
} Decoder;

typedef struct {
    Observation obs;
    ParsedRequest request;
    int pair, target[2];
    double logp, value;
} Decision;

typedef struct {
    double logp[PAIRS], entropy;
} Distribution;

typedef struct {
    Distribution pairs;
    int slots[2];
    struct {
        int head[2], mask[2];
        TargetContext context[2];
        double logp[2][4], entropy[2];
    } conditional[PAIRS];
    double entropy, value;
} Policy;

int decode(const Decoder *decoder, const float *hidden, const Decision *d, Policy *p);
int select_turn(const Policy *p, Decision *d, unsigned *seed, char *command, size_t capacity);
double likelihood(const Policy *p, const Decision *d);
double policy_distance(const Policy *old, const Policy *current);
void decoder_backward(const Decoder *decoder, Decoder *grad, const float *hidden, float *dh,
                      const Decision *d, const Policy *p, double dlogp, double dentropy, double dvalue);
