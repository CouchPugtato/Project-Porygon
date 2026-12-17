#include "teacher_replay.h"
#include "observation_builder.h"
#include "runtime_protocol.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

enum { MAX_LABELS = 16384 };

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

int load_examples(Trial *m, Step *s, Dataset *data, const char *path) {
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
            row->first = data->count == start;
            Decision *d = &row->decision;
            ActionMask mask;
            if (!parse_request_payload(&d->request,msg.payload,msg.request_id,1) ||
                d->request.team_preview || d->request.wait ||
                !raw_battle_state_update_from_request(state,&d->request) ||
                !build_action_mask_from_request(&mask,&d->request)) goto done;
            observation_from_raw_state(&d->obs,state,&d->request,&mask);
            if (m) {
                if (!trial_forward(m,d,hidden,s)) goto done;
            } else {
                static const Decoder empty;
                if (!decode(&empty,hidden,d,&s->policy)) goto done;
            }
            if (m) {
                memcpy(row->hidden,s->hidden,sizeof(hidden));
                memcpy(hidden,s->hidden,sizeof(hidden));
            }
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

