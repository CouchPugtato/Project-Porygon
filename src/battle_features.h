#pragma once
#include "candidates.h"

void battle_features(CandidateTape *t, const Decision *d, int a);
float cooperation(const Candidate *a, const Candidate *b, const float *weights, float *gradient, double delta);
