#pragma once
#include "observation.h"

enum {
    TOKENS = 62,
    WIDTH = 64,
    HEADS = 4,
    HEAD_SIZE = 16,
    INNER = 128,
    MEMORY = 128,
    EMBED = 32,
    DENSE = 96,
    LAYERS = 2,
    READOUT = 256,
    VOCAB = OBS_NUM_SPECIES + OBS_NUM_MOVES + OBS_NUM_ABILITIES + OBS_NUM_ITEMS + 3 * OBS_NUM_TYPES + 48,
    FIELD_SIZE = OBS_GLOBAL_FEATURES + 2 * OBS_SIDE_FEATURES
};

typedef float Row[WIDTH];
typedef struct {
    int owner, categories[10], count;
    float features[DENSE];
} Entity;

typedef struct {
    Entity rows[TOKENS];
    int count, active[2];
} Entities;

typedef struct {
    Row scale, shift;
} Norm;

typedef struct {
    Norm attention, feed;
    Row q[WIDTH], k[WIDTH], v[WIDTH], out[WIDTH];
    float ownership[HEADS];
    float up[WIDTH][INNER], up_bias[INNER];
    Row down[INNER], down_bias;
} Block;

typedef struct {
    float embedding[VOCAB][EMBED];
    Row project[EMBED + DENSE];
    Block blocks[LAYERS];
    Norm final;
    Row empty[2];
    float read[READOUT][MEMORY];
} Encoder;

typedef struct {
    Row input[TOKENS], norm[TOKENS], q[TOKENS], k[TOKENS], v[TOKENS], mix[TOKENS];
    float attention[HEADS][TOKENS][TOKENS];
    Row residual[TOKENS], normalized[TOKENS];
    float inner[TOKENS][INNER];
} BlockTape;

typedef struct {
    Entities tokens;
    float inputs[TOKENS][EMBED + DENSE];
    BlockTape blocks[LAYERS];
    Row output[TOKENS];
    float readout[READOUT];
} EncoderTape;

unsigned trial_random(unsigned *state);
void initialize_matrix(float *weights, int inputs, int outputs, unsigned *seed);
void linear(const float *x, const float *w, float *y, int n, int m);
void linear_backward(const float *x, const float *w, const float *dy, float *dw, float *dx, int n, int m);
void entity_tokens(Entities *tokens, const Observation *obs, const float *flat);
void encoder_init(Encoder *encoder, unsigned *seed);
void encoder_forward(const Encoder *encoder, EncoderTape *tape, float *output);
void encoder_backward(const Encoder *encoder, const EncoderTape *tape, const float *gradient, Encoder *grad);
