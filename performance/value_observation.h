#pragma once
#include "trial_store.h"
#include "observation_builder.h"
#include "runtime_protocol.h"
#include <stdio.h>
#include <string.h>

static int read_view(FILE *input, Decision *decision, RawBattleState *state) {
    raw_battle_state_init(state, 1);
    memset(decision, 0, sizeof(*decision));
    char line[65536];
    RuntimeMessage message;
    while (fgets(line, sizeof(line), input)) {
        if (!strchr(line, '\n') || !runtime_message_parse(&message, line)) return 0;
        if (message.type == RUNTIME_MSG_EVENT) {
            raw_battle_state_update_from_event_line(state, message.line);
            continue;
        }
        ActionMask mask;
        if (message.type != RUNTIME_MSG_REQUEST || strlen(message.payload) >= sizeof(message.payload) - 1 ||
            !parse_request_payload(&decision->request, message.payload, message.request_id, 1) ||
            decision->request.team_preview || decision->request.wait ||
            !raw_battle_state_update_from_request(state, &decision->request) ||
            !build_action_mask_from_request(&mask, &decision->request)) return 0;
        observation_from_raw_state(&decision->obs, state, &decision->request, &mask);
        return 1;
    }
    return 0;
}

