#include "search_targets.h"
#include "trial_model.h"
#include "id_tables.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static void require(int condition, const char *message) {
    if (!condition) {
        fprintf(stderr, "failed: %s\n", message);
        exit(1);
    }
}

static void check_loss(void) {
    double scores[] = {0.2, 0.7, 0.1};
    double probabilities[] = {-1, -3, -1000};
    const double prior[] = {-1.2, -1.2, -1.2};
    SearchLoss result;
    require(search_loss(3, scores, probabilities, prior, 0.12, &result), "finite sparse loss");
    require(result.chosen == 0 && result.preferred == 1 && result.gradient[1] < 0, "preference direction");
    double total = 0;
    for (int index = 0; index < 3; index++) {
        SearchLoss plus, minus;
        total += result.gradient[index];
        probabilities[index] += 0.00001;
        require(search_loss(3, scores, probabilities, prior, 0.12, &plus), "positive perturbation");
        probabilities[index] -= 0.00002;
        require(search_loss(3, scores, probabilities, prior, 0.12, &minus), "negative perturbation");
        probabilities[index] += 0.00001;
        require(fabs((plus.loss - minus.loss) / 0.00002 - result.gradient[index]) < 1e-7, "loss derivative");
    }
    require(fabs(total) < 1e-12, "conditional normalization");
    require(!search_loss(1, scores, probabilities, prior, 0.12, &result), "singleton rejected");
    require(!search_loss(3, scores, probabilities, prior, 0, &result), "invalid temperature");
    const double equal[] = {0.5, 0.5, 0.5};
    require(search_loss(3, equal, probabilities, probabilities, 0.12, &result), "parent baseline");
    for (int index = 0; index < 3; index++)
        require(fabs(result.gradient[index]) < 1e-12, "no policy update without search evidence");
    probabilities[0] = -INFINITY;
    require(!search_loss(3, scores, probabilities, prior, 0.12, &result), "masked command rejected");
    probabilities[0] = 0;
    require(!search_loss(3, scores, probabilities, prior, 0.12, &result), "excess mass rejected");
    scores[0] = NAN;
    probabilities[0] = -1;
    require(!search_loss(3, scores, probabilities, prior, 0.12, &result), "invalid score rejected");
}

static void check_shared_gradient(void) {
    Trial model = {0};
    Step *step = calloc(1, sizeof(*step));
    Decision decision = {0};
    float empty[MEMORY] = {0}, shared[MEMORY] = {0};
    require(step && id_tables_init() && trial_create(&model, ENTITY_GRU, 4107, 1), "create trial");
    observation_fill_demo(&decision.obs);
    memset(decision.obs.legal_mask, 0, sizeof(decision.obs.legal_mask));
    decision.request.is_doubles = 1;
    for (int slot = 0; slot < 2; slot++) {
        decision.request.slot_present[slot] = decision.request.slot_needs_choice[slot] = 1;
        decision.request.active[slot].move_target[0] = REQUEST_TARGET_NORMAL;
        decision.request.active[slot].move_id[0] = move_id_from_name("tackle");
        decision.obs.legal_mask[14 * slot] = decision.obs.legal_mask[14 * slot + 4] = 1;
        decision.target[slot] = 2;
    }
    require(trial_forward(&model, &decision, empty, step), "forward");
    float *reference = malloc(model.bytes);
    require(reference != NULL, "gradient buffer");
    for (int index = 0; index < 2; index++) {
        float gradient[MEMORY] = {0};
        decision.pair = index * 4;
        require(isfinite(likelihood(&step->policy, &decision)), "legal command");
        trial_backward(&model, step, &decision, gradient, index ? -0.4 : 0.4, 0, index ? 0 : 0.2);
    }
    memcpy(reference, model.grad, model.bytes);
    memset(model.grad, 0, model.bytes);
    for (int index = 0; index < 2; index++) {
        decision.pair = index * 4;
        trial_readout_backward(&model, step, &decision, shared, index ? -0.4 : 0.4, 0, index ? 0 : 0.2);
    }
    trial_encoder_backward(&model, step, shared);
    for (size_t index = 0; index < model.bytes / sizeof(float); index++)
        require(fabs(reference[index] - ((float *)model.grad)[index]) < 1e-5, "shared encoder gradient");
    free(reference);
    trial_free(&model);
    free(step);
}

int main(void) {
    check_loss();
    check_shared_gradient();
    puts("search target tests passed");
    return 0;
}
