#include "trial_store.h"
#include "observation_builder.h"
#include "runtime_protocol.h"
#include "id_tables.h"
#include "temperature.h"
#include <stdlib.h>
#include <string.h>

enum { BATCH = 32, MAX_LABELS = 16384, EPOCHS = 12 };
typedef struct {
    Decision decision;
    float hidden[MEMORY];
} Example;

typedef struct {
    Example *rows;
    int count, games;
} Dataset;

// use both action ids and the exact accepted command to recover the two targets
static int label(Decision *d, const Policy *p, const RuntimeMessage *msg) {
    int a = msg->action, b = msg->action2;
    if (!msg->accepted || (p->slots[0] ? a < 0 || a >= 14 : a != -1) ||
        (p->slots[1] ? b < 14 || b >= 28 : b != -1)) return 0;
    d->pair = (a < 0 ? 0 : 14*a) + (b < 0 ? 0 : b-14);
    FactorizedActionChoice choice;
    factorized_action_choice_from_flat_actions(&choice,a,b);
    for (int j=0;j<4;j++) {
        for (int k=0;k<4;k++) {
            d->target[0] = choice.slot0_target_index = j;
            d->target[1] = choice.slot1_target_index = k;
            char cmd[256];
            if (isfinite(likelihood(p,d)) && factorized_choice_to_command(&d->request,&choice,cmd,sizeof(cmd)) &&
                !strcmp(cmd,msg->command)) return 1;
        }
    }
    return 0;
}

static int load_examples(Trial *m, Step *s, Dataset *data, const char *path) {
    FILE *file = fopen(path,"rb");
    if (!file) return 0;
    RawBattleState *state = calloc(1,sizeof(*state));
    char line[65536], battle[192] = {0};
    float hidden[MEMORY] = {0};
    int pending = -1, terminal = 0, start = 0, n = 0, ok = 0;
    RuntimeMessage msg = {0};
    if (!state) goto done;
    while (fgets(line,sizeof(line),file)) {
        n++;
        if (!strchr(line,'\n') || !runtime_message_parse(&msg,line)) goto done;
        if (!*battle) {
            if (msg.type != RUNTIME_MSG_BATTLE_START || !msg.is_doubles || !*msg.battle_id) goto done;
            memcpy(battle,msg.battle_id,sizeof(battle));
            raw_battle_state_init(state,1);
            memset(hidden,0,sizeof(hidden));
            start = data->count;
            continue;
        }
        if (strcmp(battle,msg.battle_id)) goto done;
        if (pending >= 0) {
            if (msg.type != RUNTIME_MSG_DECISION || msg.accepted != 1 || msg.request_id != pending ||
                !label(&data->rows[data->count].decision,&s->policy,&msg)) goto done;
            pending = -1;
            data->count++;
        } else if (terminal) {
            if (msg.type != RUNTIME_MSG_BATTLE_END) goto done;
            data->games++;
            *battle = 0;
            terminal = 0;
        } else if (msg.type == RUNTIME_MSG_EVENT) {
            raw_battle_state_update_from_event_line(state,msg.line);
        } else if (msg.type == RUNTIME_MSG_REQUEST) {
            if (data->count >= MAX_LABELS || msg.request_id < 0 || strlen(msg.payload)>=sizeof(msg.payload)-1) goto done;
            if (data->count%256 == 0) {
                Example *next = realloc(data->rows,(data->count+256)*sizeof(Example));
                if (!next) goto done;
                data->rows = next;
            }
            Example *row = data->rows+data->count;
            memset(row,0,sizeof(*row));
            Decision *d = &row->decision;
            ActionMask mask;
            if (!parse_request_payload(&d->request,msg.payload,msg.request_id,1) ||
                d->request.team_preview || d->request.wait ||
                !raw_battle_state_update_from_request(state,&d->request) ||
                !build_action_mask_from_request(&mask,&d->request)) goto done;
            observation_from_raw_state(&d->obs,state,&d->request,&mask);
            if (!trial_forward(m,d,hidden,s)) goto done;
            memcpy(row->hidden,s->hidden,sizeof(hidden));
            memcpy(hidden,s->hidden,sizeof(hidden));
            pending = msg.request_id;
        } else if (msg.type == RUNTIME_MSG_TERMINAL && data->count>start) {
            terminal = 1;
        } else goto done;
    }
    ok = !ferror(file) && !*battle && data->games>0;
done:
    if (!ok) fprintf(stderr,"invalid demonstration %s line %d battle %s command %s\n",path,n,battle,msg.command);
    free(state);
    fclose(file);
    return ok;
}

// local optimizer state keeps supervised updates outside the ppo step count
typedef struct {
    CandidateWeights first, second;
    unsigned updates, rng;
} Fit;

static int epoch(Trial *m, Step *s, Dataset *data, Fit *fit, int number, double *loss) {
    CandidateWeights *w = candidate_weights(m,m->w), *grad = candidate_weights(m,m->grad);
    int correct = 0;
    double total = 0;
    if (fit) {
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
        candidates_prepare(&s->candidates,w,1,e->hidden,d);
        s->candidates.standalone = 1;
        if (!decode_actions(&m->w->decoder,e->hidden,d,&s->policy,&s->candidates)) return 0;
        double lp = likelihood(&s->policy,d);
        if (!isfinite(lp)) return 0;
        total -= lp;
        if (!fit) {
            if (!temper_turn(&s->policy,0)) return 0;
            correct += isfinite(likelihood(&s->policy,d));
            continue;
        }
        float dh[MEMORY] = {0};
        actions_backward(&m->w->decoder,&m->grad->decoder,e->hidden,dh,d,&s->policy,-1,0,0,&s->candidates,grad);
        if ((i+1)%BATCH == 0 || i+1 == data->count) {
            if (!adam_step((float *)w,(float *)grad,(float *)&fit->first,(float *)&fit->second,
                           sizeof(*w)/sizeof(float),++fit->updates,0.003f,i%BATCH+1)) return 0;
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
    if (argc != 7 || !id_tables_init() || !strcmp(argv[1],argv[5])) return 1;
    Trial m = {0};
    Identity id;
    Dataset train = {0}, validation = {0};
    Step *s = calloc(1,sizeof(*s));
    Fit fit = {0};
    int ok = 0, best = 0;
    double loss, minimum;
    if (!s || !load_trial(&m,argv[1],&id,1) || strcmp(id.contract,argv[2]) || m.variant ||
        !trial_extend(&m,3) || !load_examples(&m,s,&train,argv[3]) ||
        !load_examples(&m,s,&validation,argv[4]) || !epoch(&m,s,&validation,NULL,0,&minimum)) goto done;
    fit.rng = m.seed;
    for (int i=1;i<=EPOCHS;i++) {
        if (!epoch(&m,s,&train,&fit,i,&loss) || !epoch(&m,s,&validation,NULL,i,&loss)) goto done;
        if (loss < minimum) {
            if (!save_trial(&m,argv[5],argv[6])) goto done;
            minimum = loss;
            best = i;
        }
        if (i-best >= 3) break;
    }
    printf("{\"best_epoch\":%d,\"validation_nll\":%.9g,\"batch\":%d,\"rate\":0.003}\n",best,minimum,BATCH);
    ok = best>0;
done:
    free(train.rows);
    free(validation.rows);
    free(s);
    trial_free(&m);
    return !ok;
}
