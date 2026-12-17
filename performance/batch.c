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
void decoder_gradient(const float *x, const float *w, const float *dy, float *dw, float *dx, int n, int m) {
    if (!projection || n != MEMORY || m != OUTPUTS || !dx) {
        linear_backward(x, w, dy, dw, dx, n, m);
        return;
    }
    int r = projection->rows++;
    memcpy(projection->x[r], x, sizeof(projection->x[r]));
    memcpy(projection->dy[r], dy, sizeof(projection->dy[r]));
    for (int i = 0; i < n; i++) {
        float sum = 0;
        for (int j = 0; j < m; j++)
            sum += dy[j] * w[i*m+j];
        dx[i] += sum;
    }
}

static int final_distance(Lane *lane) {
    float hidden[MEMORY] = {0};
    Step *step = lane->steps;
    lane->kl = 0;
    for (int i = 0; i < lane->accepted; i++) {
        Decision *d = lane->episode->steps + i;
        if (!trial_forward(&lane->model, d, hidden, step)) return 0;
        memcpy(hidden, step->hidden, sizeof(hidden));
        double lp = likelihood(&step->policy, d);
        if (!isfinite(lp) || !isfinite(d->logp) || !isfinite(d->value)) return 0;
        lane->kl += policy_distance(lane->old + i, &step->policy);
    }
    return isfinite(lane->kl);
}

static int accumulate(Lane *lane, int epoch) {
    lane->kl = 0;
    float hidden[MEMORY] = {0};
    Decision *data = lane->episode->steps;
    for (int start = 0; start < lane->accepted; start += WINDOW) {
        int n = lane->accepted - start;
        if (n > WINDOW) n = WINDOW;
        for (int j = 0; j < n; j++) {
            Step *step = lane->steps + j;
            if (!trial_forward(&lane->model, data + start + j, hidden, step)) return 0;
            memcpy(hidden, step->hidden, sizeof(hidden));
            // reuse the forward pass already needed for backpropagation
            int i=start+j;
            if (!epoch) {
                double lp=likelihood(&step->policy,data+i);
                if (!isfinite(lp) || !isfinite(data[i].logp) || !isfinite(data[i].value) ||
                    fabs(lp-data[i].logp)>1e-6 || fabs(step->policy.value-data[i].value)>1e-6) return 0;
                lane->old[i]=step->policy;
            } else lane->kl+=policy_distance(lane->old+i,&step->policy);
        }
        float dh[MEMORY] = {0};
        for (int j = n - 1; j >= 0; j--) {
            int i = start + j;
            Step *s = lane->steps + j;
            ActionPpoSurrogate term;
            if (!action_record_ppo_surrogate(likelihood(&s->policy, data + i), data[i].logp,
                                             lane->advantage[i], 0.2, &term)) return 0;
            trial_backward(&lane->model, s, data + i, dh, -term.log_probability_gradient, -0.001,
                           s->policy.value - (data[i].value + lane->advantage[i]));
        }
    }
    return 1;
}

// replay a single public example from its own episode boundary
// the same optimizer update combines its gradient with the current rollout
static int assist(Trial *m, Coaching *coach, Step *step, int total) {
    unsigned rng = m->seed ^ ((m->updates+1u)*2654435761u);
    int index = trial_random(&rng) % coach->examples.count;
    // cap the influence of small search collections
    unsigned interval=coach->focused<16 ? 32 : coach->focused<64 ? 12 : 4;
    if (coach->focused && m->updates%interval==0) index=coach->opening[trial_random(&rng)%coach->focused];
    Example *rows = coach->examples.rows;
    int begin = index;
    while (begin>0 && !rows[begin].first) begin--;
    float hidden[MEMORY]={0}, dh[MEMORY]={0};
    for (int i=begin;i<=index;i++) {
        if (!trial_forward(m,&rows[i].decision,hidden,step)) return 0;
        memcpy(hidden,step->hidden,sizeof(hidden));
    }
    double progress = (double)(m->consumed-coach->start)/coach->budget;
    coach->weight = 0.02+0.13*(1-fmin(1,progress));
    if (!isfinite(likelihood(&step->policy,&rows[index].decision))) return 0;
    trial_backward(m,step,&rows[index].decision,dh,-coach->weight*total,0,0);
    return 1;
}

int batch_update(Trial *m, Trajectory **episodes, int count, int limit, double *kl, Coaching *coach) {
    if (count < 1 || count > LANES || limit < 1 || !m->grad) return 0;
    if (coach && (!coach->examples.count || !coach->budget || m->consumed<coach->start || device_active())) return 0;
    if (!coach && count == 1 && !device_active()) {
        Trajectory *t = episodes[0];
        return trial_update(m, t->steps, t->count, limit < t->count ? limit : t->count, t->reward, kl);
    }
    Lane lanes[LANES] = {0};
    Projection *records = device_active() ? calloc(count, sizeof(Projection)) : NULL;
    if (device_active() && !records) return 0;
    int total = 0, used = 0, ok = 0;
    for (int i = 0; i < count && total < limit; i++) {
        Lane *l = lanes + i;
        Trajectory *t = l->episode = episodes[i];
        if (t->count < 1 || t->count > MAX_STEPS || abs(t->reward) > 1) goto done;
        l->accepted = t->count < limit - total ? t->count : limit - total;
        total += l->accepted;
        used++;
        l->model = *m;
        l->model.grad = calloc(1, m->bytes);
        l->steps = calloc(WINDOW, sizeof(Step));
        l->old = calloc(l->accepted, sizeof(Policy));
        if (!l->model.grad || !l->steps || !l->old) goto done;
        double gae = 0;
        for (int j = l->accepted - 1; j >= 0; j--) {
            double next = j + 1 == t->count ? t->reward : t->steps[j+1].value;
            l->advantage[j] = gae = next - t->steps[j].value + 0.95 * gae;
        }
    }
    for (int epoch = 0; epoch < 2; epoch++) {
        int valid = 1;
        #pragma omp parallel for num_threads(used) reduction(&:valid)
        for (int i = 0; i < used; i++) {
            Lane *l = lanes + i;
            memset(l->model.grad, 0, m->bytes);
            projection = records ? records + i : NULL;
            if (projection) projection->rows = 0;
            valid &= accumulate(l,epoch);
            projection = NULL;
        }
        if (!valid) goto done;
        if (epoch) {
            double interim=0;
            for (int i=0;i<used;i++) interim+=lanes[i].kl/total;
            if (!isfinite(interim) || interim>0.05) goto done;
        }
        // stable reduction order across worker counts
        for (int i = 0; i < used; i++)
            for (size_t j = 0; j < m->bytes / sizeof(float); j++)
                ((float *)m->grad)[j] += ((float *)lanes[i].model.grad)[j];
        if (coach && !assist(m,coach,lanes[0].steps,total)) goto done;
        if (records && !device_project(records, used, *m->grad->decoder.weights)) goto done;
        if (!(records ? device_adam(m, total) : trial_adam(m, 0.00003f, total))) goto done;
        if (!epoch) continue;
        #pragma omp parallel for num_threads(used) reduction(&:valid)
        for (int i = 0; i < used; i++) valid &= final_distance(lanes + i);
        if (!valid) goto done;
        *kl = 0;
        for (int i = 0; i < used; i++) *kl += lanes[i].kl / total;
        if (!isfinite(*kl) || *kl > 0.05) goto done;
    }
    m->consumed += total;
    ok = 1;
done:
    for (int i = 0; i < used; i++) {
        free(lanes[i].steps);
        free(lanes[i].old);
        free(lanes[i].model.grad);
    }
    free(records);
    return ok;
}
