#pragma once
#include "teacher_replay.h"

enum { LANES = 4 };

typedef struct {
    float x[MAX_STEPS][MEMORY];
    float dy[MAX_STEPS][OUTPUTS];
    int rows;
} Projection;

typedef struct {
    Dataset examples;
    unsigned start, budget, focused;
    int opening[256];
    double weight;
} Coaching;

typedef struct {
    Weights *gradient;
    Step *steps;
    Policy *policies;
    size_t bytes;
    int capacity;
} BatchBuffer;

void release_batch(BatchBuffer *buffers);
int batch_update(BatchBuffer *buffers, Trial *model, Trajectory **episodes, int count, int limit, double *kl, Coaching *coach);
int device_open(const char *path, int mixed);
int device_active(void);
int device_adam(Trial *model, int count);
int device_sync(Trial *model);
int device_project(Projection *records, int count, float *weights);
void device_close(void);
double device_seconds(void);

