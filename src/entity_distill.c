#include "teacher_replay.h"
#include "temperature.h"
#include "id_tables.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

enum { BATCH = 32, ALTERNATIVES = 3 };

typedef struct {
    double weight;
    int a, b;
    char command[128];
} Alternative;

typedef struct {
    double priority;
    int count;
    Alternative choices[ALTERNATIVES];
} Target;

// each row starts with the accepted command to catch shifted labels
static Target *read_targets(const char *path, const Dataset *data) {
    FILE *file=fopen(path,"rb");
    if (!file) return NULL;
    Target *rows=calloc(data->count,sizeof(*rows));
    if (!rows) goto fail;
    for (int i=0;i<data->count;i++) {
        Target *r=rows+i;
        int index;
        if (fscanf(file,"%d %lf %d",&index,&r->priority,&r->count)!=3 || index!=i ||
            !(r->priority>=1 && r->priority<=4) || r->count<1 || r->count>ALTERNATIVES) goto fail;
        double sum=0;
        for (int j=0;j<r->count;j++) {
            Alternative *a=r->choices+j;
            if (fscanf(file,"%lf %d %d %127[^\r\n]",&a->weight,&a->a,&a->b,a->command)!=4 ||
                !(a->weight>0 && a->weight<=1)) goto fail;
            sum+=a->weight;
        }
        if (fabs(sum-1)>1e-6) goto fail;
    }
    char extra;
    if (fscanf(file," %c",&extra)!=EOF || ferror(file)) goto fail;
    fclose(file);
    return rows;
fail:
    fclose(file);
    free(rows);
    return NULL;
}

static int epoch(Trial *m, Step *s, Dataset *data, const Target *targets, int full,
                 unsigned *updates, int number, double *loss) {
    CandidateWeights *w=candidate_weights(m,m->w), *grad=candidate_weights(m,m->grad);
    float hidden[MEMORY]={0};
    int correct=0, batch=0;
    double total=0;
    for (int i=0;i<data->count;i++) {
        Example *e=data->rows+i;
        Decision *d=&e->decision;
        if (full) {
            if (e->first) memset(hidden,0,sizeof(hidden));
            if (!trial_forward(m,d,hidden,s)) return 0;
            memcpy(hidden,s->hidden,sizeof(hidden));
        } else {
            prepare_actions(&s->candidates,w,m->variant,e->hidden,d);
            if (!decode_actions(&m->w->decoder,e->hidden,d,&s->policy,&s->candidates)) return 0;
        }
        double lp=likelihood(&s->policy,d);
        if (!isfinite(lp)) return 0;
        total-=lp;
        if (!targets) {
            if (!temper_turn(&s->policy,0)) return 0;
            correct+=isfinite(likelihood(&s->policy,d));
            continue;
        }
        const Target *r=targets+i;
        float dh[MEMORY]={0};
        // accumulate all alternative gradients before one pass through the encoder
        for (int j=r->count-1;j>=0;j--) {
            const Alternative *a=r->choices+j;
            Decision alt=*d;
            if (!match_command(&alt,&s->policy,a->a,a->b,a->command)) return 0;
            if (!j && (alt.pair!=d->pair || alt.target[0]!=d->target[0] || alt.target[1]!=d->target[1])) return 0;
            double delta=-a->weight*r->priority;
            if (!j && full) trial_backward(m,s,d,dh,delta,0,0);
            else actions_backward(&m->w->decoder,&m->grad->decoder,full?s->hidden:e->hidden,dh,
                                  &alt,&s->policy,delta,0,0,&s->candidates,grad);
        }
        if (++batch==BATCH || i+1==data->count) {
            ++*updates;
            if (!adam_step((float *)w,(float *)grad,(float *)candidate_weights(m,m->first),
                           (float *)candidate_weights(m,m->second),sizeof(BattleWeights)/sizeof(float),
                           *updates,0.00025f,batch)) return 0;
            if (full) {
                size_t prefix=(unsigned char *)w-(unsigned char *)m->w;
                if (!adam_step((float *)m->w,(float *)m->grad,(float *)m->first,(float *)m->second,
                               prefix/sizeof(float),*updates,0.00001f,batch)) return 0;
            } else memset(m->grad,0,m->bytes);
            batch=0;
        }
    }
    *loss=total/data->count;
    if (!targets) printf("{\"epoch\":%d,\"nll\":%.9g,\"accuracy\":%.9g,\"labels\":%d}\n",
                         number,*loss,(double)correct/data->count,data->count);
    return isfinite(*loss);
}

int main(int argc,char **argv) {
    if (argc!=9 || !id_tables_init() || !strcmp(argv[1],argv[6])) return 1;
    int full=!strcmp(argv[8],"full");
    if (!full && strcmp(argv[8],"frozen")) return 1;
    Trial m={0};
    Identity id;
    Dataset train={0},val={0};
    Step *s=calloc(1,sizeof(*s));
    Target *targets=NULL;
    unsigned updates=0;
    int ok=0,best=0;
    double loss,minimum;
    if (!s || !load_trial(&m,argv[1],&id,1) || strcmp(id.contract,argv[2]) || m.variant!=4 ||
        !load_examples(&m,s,&train,argv[3]) || !load_examples(&m,s,&val,argv[4]) ||
        !(targets=read_targets(argv[5],&train))) goto done;
    if (!epoch(&m,s,&val,NULL,full,&updates,0,&minimum) || !save_trial(&m,argv[6],argv[7])) goto done;
    // separate supervised moments from the stored reinforcement learning optimizer
    Weights *first=m.first,*second=m.second;
    m.first=calloc(1,m.bytes);
    m.second=calloc(1,m.bytes);
    if (m.first && m.second) for (int n=1;n<=3;n++) {
        if (!epoch(&m,s,&train,targets,full,&updates,n,&loss) ||
            !epoch(&m,s,&val,NULL,full,&updates,n,&loss)) break;
        if (loss<minimum) {
            Trial snapshot=m;
            snapshot.first=first;
            snapshot.second=second;
            if (!save_trial(&snapshot,argv[6],argv[7])) break;
            minimum=loss;
            best=n;
        }
        if (n==3) ok=1;
    }
    free(m.first);
    free(m.second);
    m.first=first;
    m.second=second;
    if (ok) printf("{\"best\":%d,\"training_labels\":%d}\n",best,train.count);
done:
    if (!ok) fprintf(stderr,"distillation failed after %u updates\n",updates);
    free(targets);
    free(train.rows);
    free(val.rows);
    free(s);
    trial_free(&m);
    return !ok;
}
