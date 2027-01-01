#include "search_targets.h"
#include <math.h>

int search_loss(int count, const double *scores, const double *log_probabilities,
                const double *parent_log_probabilities, double temperature, SearchLoss *result) {
    if (count < 2 || count > SEARCH_LIMIT || !(temperature > 0) || !isfinite(temperature)) return 0;
    *result = (SearchLoss){0};
    double teacher_peak = -INFINITY, teacher[SEARCH_LIMIT];
    for (int index = 0; index < count; index++) {
        if (!(scores[index] >= 0 && scores[index] <= 1) ||
            !isfinite(log_probabilities[index]) || log_probabilities[index] > 0) return 0;
        teacher[index] = parent_log_probabilities[index] + scores[index] / temperature;
        if (!isfinite(teacher[index]) || parent_log_probabilities[index] > 0) return 0;
        teacher_peak = fmax(teacher_peak, teacher[index]);
        if (scores[index] > scores[result->preferred]) result->preferred = index;
        if (log_probabilities[index] > log_probabilities[result->chosen]) result->chosen = index;
    }

    double student[SEARCH_LIMIT];
    double teacher_total = 0, student_total = 0;
    double peak = log_probabilities[result->chosen];
    for (int index = 0; index < count; index++) {
        teacher[index] = exp(teacher[index] - teacher_peak);
        student[index] = exp(log_probabilities[index] - peak);
        teacher_total += teacher[index];
        student_total += student[index];
    }
    result->mass = exp(peak) * student_total;
    if (result->mass > 1.00001) return 0;
    for (int index = 0; index < count; index++) {
        double target = teacher[index] / teacher_total;
        result->gradient[index] = student[index] / student_total - target;
        result->loss += target * (log(student_total) - (log_probabilities[index] - peak));
    }
    return isfinite(result->loss);
}
