#include "batch.h"
#include "ppo_surrogate.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    Trial model;
    Trajectory *episode;
    Step *steps;
    Policy *old;
    int accepted;
    double advantage[MAX_STEPS];
    double kl;
} Lane;

static _Thread_local Projection *projection;

// keep recurrent derivatives local while collecting the decoder outer products
void decoder_gradient(const float *inputs, const float *weights, const float *outputGradient, float *weightGradient, float *inputGradient, int inputCount, int outputCount) {
    if (!projection || inputCount != MEMORY || outputCount != OUTPUTS || !inputGradient) {
        linear_backward(inputs, weights, outputGradient, weightGradient, inputGradient, inputCount, outputCount);
        return;
    }
    int row = projection->rows++;
    memcpy(projection->x[row], inputs, sizeof(projection->x[row]));
    memcpy(projection->dy[row], outputGradient, sizeof(projection->dy[row]));
    for (int input = 0; input < inputCount; input++) {
        float sum = 0;
        for (int output = 0; output < outputCount; output++)
            sum += outputGradient[output] * weights[input*outputCount+output];
        inputGradient[input] += sum;
    }
}

static int final_distance(Lane *lane) {
    float hidden[MEMORY] = {0};
    Step *step = lane->steps;
    lane->kl = 0;
    for (int index = 0; index < lane->accepted; index++) {
        Decision *decision = lane->episode->steps + index;
        if (!trial_forward(&lane->model, decision, hidden, step)) return 0;
        memcpy(hidden, step->hidden, sizeof(hidden));
        double logProbability = likelihood(&step->policy, decision);
        if (!isfinite(logProbability) || !isfinite(decision->logp) || !isfinite(decision->value)) return 0;
        lane->kl += policy_distance(lane->old + index, &step->policy);
    }
    return isfinite(lane->kl);
}

static int accumulate(Lane *lane, int epoch) {
    lane->kl = 0;
    float hidden[MEMORY] = {0};
    Decision *data = lane->episode->steps;
    for (int start = 0; start < lane->accepted; start += WINDOW) {
        int length = lane->accepted - start;
        if (length > WINDOW) length = WINDOW;
        for (int offset = 0; offset < length; offset++) {
            Step *step = lane->steps + offset;
            if (!trial_forward(&lane->model, data + start + offset, hidden, step)) return 0;
            memcpy(hidden, step->hidden, sizeof(hidden));
            // reuse the forward pass already needed for backpropagation
            int index=start+offset;
            if (!epoch) {
                double logProbability=likelihood(&step->policy,data+index);
                if (!isfinite(logProbability) || !isfinite(data[index].logp) || !isfinite(data[index].value) ||
                    fabs(logProbability-data[index].logp)>1e-6 || fabs(step->policy.value-data[index].value)>1e-6) return 0;
                lane->old[index]=step->policy;
            } else lane->kl+=policy_distance(lane->old+index,&step->policy);
        }
        float hiddenGradient[MEMORY] = {0};
        for (int offset = length - 1; offset >= 0; offset--) {
            int index = start + offset;
            Step *step = lane->steps + offset;
            ActionPpoSurrogate term;
            if (!action_record_ppo_surrogate(likelihood(&step->policy, data + index), data[index].logp,
                                             lane->advantage[index], 0.2, &term)) return 0;
            trial_backward(&lane->model, step, data + index, hiddenGradient, -term.log_probability_gradient, -0.001,
                           step->policy.value - (data[index].value + lane->advantage[index]));
        }
    }
    return 1;
}

// replay a single public example from its own episode boundary
// the same optimizer update combines its gradient with the current rollout
static int assist(Trial *model, Coaching *coach, Step *step, int total) {
    unsigned rng = model->seed ^ ((model->updates+1u)*2654435761u);
    int index = trial_random(&rng) % coach->examples.count;
    // cap the influence of small search collections
    unsigned interval=coach->focused<16 ? 32 : coach->focused<64 ? 12 : 4;
    if (coach->focused && model->updates%interval==0) index=coach->opening[trial_random(&rng)%coach->focused];
    Example *rows = coach->examples.rows;
    int begin = index;
    while (begin>0 && !rows[begin].first) begin--;
    float hidden[MEMORY]={0}, hiddenGradient[MEMORY]={0};
    for (int position=begin;position<=index;position++) {
        if (!trial_forward(model,&rows[position].decision,hidden,step)) return 0;
        memcpy(hidden,step->hidden,sizeof(hidden));
    }
    double progress = (double)(model->consumed-coach->start)/coach->budget;
    coach->weight = 0.02+0.13*(1-fmin(1,progress));
    if (!isfinite(likelihood(&step->policy,&rows[index].decision))) return 0;
    trial_backward(model,step,&rows[index].decision,hiddenGradient,-coach->weight*total,0,0);
    return 1;
}

void release_batch(BatchBuffer *buffers) {
    for (int index = 0; index < LANES; index++) {
        free(buffers[index].steps);
        free(buffers[index].policies);
        free(buffers[index].gradient);
        buffers[index] = (BatchBuffer){0};
    }
}

static int prepare_lane(Lane *lane, BatchBuffer *buffer, const Trial *model) {
    if (buffer->bytes < model->bytes) {
        Weights *gradient = realloc(buffer->gradient, model->bytes);
        if (!gradient) return 0;
        buffer->gradient = gradient;
        buffer->bytes = model->bytes;
    }
    if (!buffer->steps) buffer->steps = calloc(WINDOW, sizeof(Step));
    if (!buffer->steps) return 0;
    if (buffer->capacity < lane->accepted) {
        Policy *policies = realloc(buffer->policies, lane->accepted * sizeof(Policy));
        if (!policies) return 0;
        buffer->policies = policies;
        buffer->capacity = lane->accepted;
    }
    lane->model = *model;
    lane->model.grad = buffer->gradient;
    lane->steps = buffer->steps;
    lane->old = buffer->policies;
    return 1;
}

int batch_update(BatchBuffer *buffers, Trial *model, Trajectory **episodes, int count, int limit, double *kl, Coaching *coach) {
    if (count < 1 || count > LANES || limit < 1 || !model->grad) return 0;
    if (coach && (!coach->examples.count || !coach->budget || model->consumed<coach->start || device_active())) return 0;
    if (!coach && count == 1 && !device_active()) {
        Trajectory *episode = episodes[0];
        return trial_update(model, episode->steps, episode->count, limit < episode->count ? limit : episode->count, episode->reward, kl);
    }
    Lane lanes[LANES] = {0};
    Projection *records = device_active() ? calloc(count, sizeof(Projection)) : NULL;
    if (device_active() && !records) return 0;
    int total = 0, used = 0, ok = 0;
    for (int laneIndex = 0; laneIndex < count && total < limit; laneIndex++) {
        Lane *lane = lanes + laneIndex;
        Trajectory *episode = lane->episode = episodes[laneIndex];
        if (episode->count < 1 || episode->count > MAX_STEPS || abs(episode->reward) > 1) goto done;
        lane->accepted = episode->count < limit - total ? episode->count : limit - total;
        total += lane->accepted;
        used++;
        if (!prepare_lane(lane, buffers + laneIndex, model)) goto done;
        double gae = 0;
        for (int position = lane->accepted - 1; position >= 0; position--) {
            double next = position + 1 == episode->count ? episode->reward : episode->steps[position+1].value;
            lane->advantage[position] = gae = next - episode->steps[position].value + 0.95 * gae;
        }
    }
    for (int epoch = 0; epoch < 2; epoch++) {
        int valid = 1;
        #pragma omp parallel for num_threads(used) reduction(&:valid)
        for (int laneIndex = 0; laneIndex < used; laneIndex++) {
            Lane *lane = lanes + laneIndex;
            memset(lane->model.grad, 0, model->bytes);
            projection = records ? records + laneIndex : NULL;
            if (projection) projection->rows = 0;
            valid &= accumulate(lane,epoch);
            projection = NULL;
        }
        if (!valid) goto done;
        if (epoch) {
            double interim=0;
            for (int laneIndex=0;laneIndex<used;laneIndex++) interim+=lanes[laneIndex].kl/total;
            if (!isfinite(interim) || interim>0.05) goto done;
        }
        // stable reduction order across worker counts
        #pragma omp parallel for num_threads(used) schedule(static)
        for (size_t weight = 0; weight < model->bytes / sizeof(float); weight++) {
            float sum = ((float *)model->grad)[weight];
            for (int index = 0; index < used; index++)
                sum += ((float *)lanes[index].model.grad)[weight];
            ((float *)model->grad)[weight] = sum;
        }
        if (coach && !assist(model,coach,lanes[0].steps,total)) goto done;
        if (records && !device_project(records, used, *model->grad->decoder.weights)) goto done;
        if (!(records ? device_adam(model, total) : trial_adam(model, 0.00003f, total))) goto done;
        if (!epoch) continue;
        #pragma omp parallel for num_threads(used) reduction(&:valid)
        for (int laneIndex = 0; laneIndex < used; laneIndex++) valid &= final_distance(lanes + laneIndex);
        if (!valid) goto done;
        *kl = 0;
        for (int laneIndex = 0; laneIndex < used; laneIndex++) *kl += lanes[laneIndex].kl / total;
        if (!isfinite(*kl) || *kl > 0.05) goto done;
    }
    model->consumed += total;
    ok = 1;
done:
    free(records);
    return ok;
}
