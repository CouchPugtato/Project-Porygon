#include "teacher_replay.h"
#include "id_tables.h"
#include "temperature.h"
#include <stdlib.h>
#include <string.h>

enum { BATCH = 32, EPOCHS = 12 };

// local optimizer state keeps supervised updates outside the ppo step count
typedef struct {
    BattleWeights first, second;
    Block block_first, block_second;
    unsigned updates, rng;
} Fit;

static int epoch(Trial *m, Step *s, Dataset *data, Fit *fit, int number, double *loss, int tune) {
    CandidateWeights *w = candidate_weights(m,m->w), *grad = candidate_weights(m,m->grad);
    int correct = 0;
    double total = 0;
    float hidden[MEMORY] = {0};
    if (fit && !tune) {
        for (int i=data->count-1;i>0;i--) {
            int j = trial_random(&fit->rng) % (i+1);
            Example tmp = data->rows[i];
            data->rows[i] = data->rows[j];
            data->rows[j] = tmp;
        }
    }
    for (int i=0;i<data->count;i++) {
        const Example *e = data->rows+i;
        const Decision *d = &e->decision;
        if (tune) {
            // replay in battle order with a detached recurrent state
            if (e->first) memset(hidden,0,sizeof(hidden));
            if (!trial_forward(m,d,hidden,s)) return 0;
            memcpy(hidden,s->hidden,sizeof(hidden));
        } else {
            prepare_actions(&s->candidates,w,m->variant,e->hidden,d);
            if (!decode_actions(&m->w->decoder,e->hidden,d,&s->policy,&s->candidates)) return 0;
        }
        double lp = likelihood(&s->policy,d);
        if (!isfinite(lp)) return 0;
        total -= lp;
        if (!fit) {
            if (!temper_turn(&s->policy,0)) return 0;
            correct += isfinite(likelihood(&s->policy,d));
            continue;
        }
        float dh[MEMORY] = {0};
        if (tune) trial_backward(m,s,d,dh,-1,0,0);
        else actions_backward(&m->w->decoder,&m->grad->decoder,e->hidden,dh,d,&s->policy,-1,0,0,&s->candidates,grad);
        if ((i+1)%BATCH == 0 || i+1 == data->count) {
            if (!adam_step((float *)w,(float *)grad,(float *)&fit->first,(float *)&fit->second,
                           (m->variant==4?sizeof(BattleWeights):sizeof(*w))/sizeof(float),
                           ++fit->updates,tune?0.0002f:0.003f,i%BATCH+1)) return 0;
            if (tune) {
                Encoder *p=representation(m->w,m->inputs), *g=representation(m->grad,m->inputs);
                if (!adam_step((float *)&p->blocks[LAYERS-1],(float *)&g->blocks[LAYERS-1],
                               (float *)&fit->block_first,(float *)&fit->block_second,
                               sizeof(Block)/sizeof(float),fit->updates,0.00001f,i%BATCH+1)) return 0;
                memset(m->grad,0,m->bytes);
            }
        }
    }
    *loss = total/data->count;
    printf("{\"split\":\"%s\",\"epoch\":%d,\"games\":%d,\"labels\":%d,\"nll\":%.9g",
           fit?"train":"validation",number,data->games,data->count,*loss);
    if (!fit) printf(",\"full_turn_accuracy\":%.9g",(double)correct/data->count);
    puts("}");
    fflush(stdout);
    return isfinite(*loss);
}

int main(int argc, char **argv) {
    int tune = argc==8 && !strcmp(argv[7],"tune");
    int field = argc==8 && !strcmp(argv[7],"field");
    if ((argc != 7 && !tune && !field) || !id_tables_init() || !strcmp(argv[1],argv[5])) return 1;
    Trial m = {0};
    Identity id;
    Dataset train = {0}, validation = {0};
    Step *s = calloc(1,sizeof(*s));
    Fit *fit = calloc(1,sizeof(*fit));
    int ok = 0, best = 0;
    double loss, minimum;
    if (!s || !fit || !load_trial(&m,argv[1],&id,1) || strcmp(id.contract,argv[2]) || (!field && !tune && m.variant) ||
        !trial_extend(&m,field||tune?4:3) || !load_examples(&m,s,&train,argv[3]) ||
        !load_examples(&m,s,&validation,argv[4]) || !epoch(&m,s,&validation,NULL,0,&minimum,tune)) goto done;
    fit->rng = m.seed;
    if (field && id.consumed && argc==8) {
        char initial[1024];
        int length=snprintf(initial,sizeof(initial),"%s.initial",argv[5]);
        if (length<0 || length>=(int)sizeof(initial) || !save_trial(&m,initial,argv[6])) goto done;
    }
    if ((field || tune) && !save_trial(&m,argv[5],argv[6])) goto done;
    for (int i=1;i<=(tune?2:EPOCHS);i++) {
        if (!epoch(&m,s,&train,fit,i,&loss,tune) || !epoch(&m,s,&validation,NULL,i,&loss,tune)) goto done;
        if (loss < minimum) {
            if (!save_trial(&m,argv[5],argv[6])) goto done;
            minimum = loss;
            best = i;
        }
        if (i-best >= 3) break;
    }
    printf("{\"best_epoch\":%d,\"validation_nll\":%.9g,\"batch\":%d,\"rate\":%.5g}\n",best,minimum,BATCH,tune?0.0002:0.003);
    ok = best>0 || field || tune;
done:
    free(fit);
    free(train.rows);
    free(validation.rows);
    free(s);
    trial_free(&m);
    return !ok;
}
