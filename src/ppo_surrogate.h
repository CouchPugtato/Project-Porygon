#pragma once
#include <math.h>

typedef struct {
    double ratio, surrogate, log_probability_gradient;
    int clipped;
} ActionPpoSurrogate;

// unfloored double precision full turn likelihoods gradient is with respect
// to current log probability holding the advantage and behavior fixed
static inline int action_record_ppo_surrogate(double current_log, double behavior_log, double advantage,
                                              double epsilon, ActionPpoSurrogate *result) {
    if (!result || !isfinite(current_log) || current_log > 0 || !isfinite(behavior_log) || behavior_log > 0 ||
        !isfinite(advantage) || !isfinite(epsilon) || epsilon <= 0 || epsilon > (double).2f)
        return 0;
    double ratio = exp(current_log - behavior_log);
    if (!isfinite(ratio) || ratio <= 0)
        return 0;
    double clipped_ratio = fmax(1 - epsilon, fmin(1 + epsilon, ratio));
    ActionPpoSurrogate proposed = {ratio, fmin(ratio * advantage, clipped_ratio * advantage), 0, 0};
    proposed.clipped = (advantage > 0 && ratio > 1 + epsilon) || (advantage < 0 && ratio < 1 - epsilon);
    proposed.log_probability_gradient = proposed.clipped ? 0 : ratio * advantage;
    if (!isfinite(proposed.surrogate) || !isfinite(proposed.log_probability_gradient))
        return 0;
    *result = proposed;
    return 1;
}
