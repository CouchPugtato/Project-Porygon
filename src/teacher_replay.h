#pragma once
#include "trial_store.h"

typedef struct {
    Decision decision;
    int first;
    float hidden[MEMORY];
} Example;

typedef struct {
    Example *rows;
    int count, games;
} Dataset;

int load_examples(Trial *m, Step *s, Dataset *data, const char *path);

int match_command(Decision *d, const Policy *p, int a, int b, const char *command);
