#pragma once

enum { SEARCH_LIMIT = 32 };

typedef struct {
    double loss, mass, gradient[SEARCH_LIMIT];
    int chosen, preferred;
} SearchLoss;

int search_loss(int count, const double *scores, const double *log_probabilities,
                const double *parent_log_probabilities, double temperature, SearchLoss *result);
