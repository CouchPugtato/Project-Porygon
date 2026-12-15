#include "entity_encoder.h"
#include <math.h>
#include <string.h>

unsigned trial_random(unsigned *state) {
    unsigned x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return *state = x;
}

void initialize_matrix(float *w, int n, int m, unsigned *seed) {
    float scale = sqrtf(6.0f / (n + m));
    for (int i = 0; i < n * m; ++i)
        w[i] = (trial_random(seed) / 2147483648.0f - 1) * scale;
}

// input major rows for contiguous accumulation
void linear(const float *x, const float *w, float *restrict y, int n, int m) {
    for (int i = 0; i < n; ++i) {
        if (!x[i])
            continue;
        for (int j = 0; j < m; ++j)
            y[j] += x[i] * w[i * m + j];
    }
}

void linear_backward(const float *x, const float *w, const float *dy, float *restrict dw, float *restrict dx,
                     int n, int m) {
    for (int i = 0; i < n; ++i) {
        float sum = 0;
        for (int j = 0; j < m; ++j) {
            dw[i * m + j] += x[i] * dy[j];
            sum += dy[j] * w[i * m + j];
        }
        if (dx)
            dx[i] += sum;
    }
}

enum {
    SPECIES = 0,
    MOVE = OBS_NUM_SPECIES,
    ITEM = MOVE + OBS_NUM_MOVES,
    ABILITY = ITEM + OBS_NUM_ITEMS,
    TYPE = ABILITY + OBS_NUM_ABILITIES,
    ROLE = TYPE + 3 * OBS_NUM_TYPES,
    MOVE_SIZE = 6 + OBS_NUM_MOVES + OBS_NUM_TYPES
};
_Static_assert(FIELD_SIZE <= DENSE, "field capacity");
_Static_assert(OBS_POKEMON_FEATURES == 15 + 3 * OBS_NUM_TYPES + OBS_NUM_SPECIES + OBS_NUM_ITEMS +
                                           OBS_NUM_ABILITIES + 18 + 47 + 4 * MOVE_SIZE,
               "pokemon layout");

static void category(Entity *e, int base, int index, int size) {
    e->categories[e->count++] = base + (index >= 0 && index < size ? index : 0);
}

static Entity *add(Entities *t, int owner, int kind) {
    Entity *e = &t->rows[t->count++];
    e->owner = owner;
    category(e, ROLE, kind, 4);
    if (owner >= 0) {
        category(e, ROLE + 4, owner >= 6, 2);
        if (owner < 6)
            category(e, ROLE + 6, owner, 6);
    }
    return e;
}

void entity_tokens(Entities *t, const Observation *obs, const float *flat) {
    memset(t, 0, sizeof(*t));
    t->active[0] = t->active[1] = -1;
    Entity *decision = add(t, -1, 0);
    for (int i = 0; i < 28; ++i)
        decision->features[i] = obs->legal_mask[i];
    memcpy(add(t, -1, 1)->features, flat, FIELD_SIZE * sizeof(float));
    for (int i = 0; i < 12; ++i) {
        const ObsPokemon *p = i < 6 ? obs->self_team + i : obs->opp_team + i - 6;
        const float *f = flat + FIELD_SIZE + i * OBS_POKEMON_FEATURES;
        if (i < 6 && p->active && !p->fainted && p->active_slot >= 1 && p->active_slot <= 2)
            t->active[p->active_slot - 1] = t->count;
        Entity *e = add(t, i, 2);
        category(e, ROLE + 12, p->active_slot, 3);
        // flags health and status followed by knowledge modes and volatile counters
        memcpy(e->features, f, 15 * sizeof(float));
        f += 15;
        const int sizes[] = {19, 19, OBS_NUM_SPECIES, OBS_NUM_ITEMS, OBS_NUM_ABILITIES, 19};
        const int offsets[] = {TYPE, TYPE + 19, SPECIES, ITEM, ABILITY, TYPE + 38};
        const int ids[] = {p->type1_id, p->type2_id,   p->species_id,
                           p->item_id,  p->ability_id, p->tera_type_id};
        for (int k = 0; k < 6; k++) {
            category(e, offsets[k], ids[k], sizes[k]);
            f += sizes[k];
            memcpy(e->features + 15 + 3 * k, f, 3 * sizeof(float));
            f += 3;
        }
        memcpy(e->features + 33, f, 47 * sizeof(float));
        f += 47;
        for (int j = 0; j < 4; j++, f += MOVE_SIZE) {
            Entity *move = add(t, i, 3);
            category(move, ROLE + 15, j, 4);
            category(move, MOVE, p->move_id[j], OBS_NUM_MOVES);
            category(move, TYPE, p->move_type_id[j], OBS_NUM_TYPES);
            memcpy(move->features, f, 6 * sizeof(float));
        }
    }
}

void encoder_init(Encoder *e, unsigned *seed) {
    memset(e, 0, sizeof(*e));
    for (int i = 0; i < VOCAB; i++)
        initialize_matrix(e->embedding[i], 1, EMBED, seed);
    initialize_matrix(*e->project, EMBED + DENSE, WIDTH, seed);
    initialize_matrix(*e->read, READOUT, MEMORY, seed);
    for (int i = 0; i < WIDTH; i++)
        e->final.scale[i] = 1;
    for (int l = 0; l < LAYERS; l++) {
        Block *b = &e->blocks[l];
        for (int i = 0; i < WIDTH; i++)
            b->attention.scale[i] = b->feed.scale[i] = 1;
        initialize_matrix(*b->q, WIDTH, WIDTH, seed);
        initialize_matrix(*b->k, WIDTH, WIDTH, seed);
        initialize_matrix(*b->v, WIDTH, WIDTH, seed);
        initialize_matrix(*b->out, WIDTH, WIDTH, seed);
        initialize_matrix(*b->up, WIDTH, INNER, seed);
        initialize_matrix(*b->down, INNER, WIDTH, seed);
    }
}

static float standardize(const float *x, float *z) {
    double sum = 0, variance = 0;
    for (int j = 0; j < WIDTH; j++)
        sum += x[j];
    for (int j = 0; j < WIDTH; j++) {
        z[j] = x[j] - sum / WIDTH;
        variance += z[j] * z[j];
    }
    float inv = 1 / sqrt(variance / WIDTH + 1e-5);
    for (int j = 0; j < WIDTH; j++)
        z[j] *= inv;
    return inv;
}

static void normalize(const Norm *p, const float *x, float *y) {
    standardize(x, y);
    for (int j = 0; j < WIDTH; j++)
        y[j] = y[j] * p->scale[j] + p->shift[j];
}

static void norm_backward(const Norm *p, Norm *g, const float *x, const float *dy, float *dx) {
    Row z;
    float inv = standardize(x, z), sum = 0, dot = 0;
    for (int j = 0; j < WIDTH; j++) {
        g->scale[j] += dy[j] * z[j];
        g->shift[j] += dy[j];
        sum += dy[j] * p->scale[j];
        dot += dy[j] * p->scale[j] * z[j];
    }
    for (int j = 0; j < WIDTH; j++)
        dx[j] += inv * (dy[j] * p->scale[j] - (sum + dot * z[j]) / WIDTH);
}

static int related(const Entities *t, int i, int j) {
    return t->rows[i].owner >= 0 && t->rows[i].owner == t->rows[j].owner;
}

static void attend(const Block *b, BlockTape *a, const Entities *t, int i, int h) {
    float *scores = a->attention[h][i], peak = -INFINITY, total = 0;
    int start = h * HEAD_SIZE;
    for (int j = 0; j < t->count; j++) {
        float dot = 0;
        for (int d = start; d < start + HEAD_SIZE; d++)
            dot += a->q[i][d] * a->k[j][d];
        scores[j] = dot * 0.25f + related(t, i, j) * b->ownership[h];
        peak = fmaxf(peak, scores[j]);
    }
    for (int j = 0; j < t->count; j++)
        total += (scores[j] = expf(scores[j] - peak));
    for (int j = 0; j < t->count; j++) {
        scores[j] /= total;
        for (int d = start; d < start + HEAD_SIZE; d++)
            a->mix[i][d] += scores[j] * a->v[j][d];
    }
}

void encoder_forward(const Encoder *e, EncoderTape *a, float *output) {
    const Entities *t = &a->tokens;
    memset(a->blocks, 0, sizeof(a->blocks));
    memset(a->inputs, 0, sizeof(a->inputs));
    for (int i = 0; i < t->count; i++) {
        const Entity *token = &t->rows[i];
        for (int k = 0; k < token->count; k++)
            for (int j = 0; j < EMBED; j++)
                a->inputs[i][j] += e->embedding[token->categories[k]][j];
        memcpy(a->inputs[i] + EMBED, token->features, sizeof(token->features));
        linear(a->inputs[i], *e->project, a->blocks[0].input[i], EMBED + DENSE, WIDTH);
    }
    for (int l = 0; l < LAYERS; l++) {
        const Block *b = &e->blocks[l];
        BlockTape *u = &a->blocks[l];
        for (int i = 0; i < t->count; i++) {
            normalize(&b->attention, u->input[i], u->norm[i]);
            linear(u->norm[i], *b->q, u->q[i], WIDTH, WIDTH);
            linear(u->norm[i], *b->k, u->k[i], WIDTH, WIDTH);
            linear(u->norm[i], *b->v, u->v[i], WIDTH, WIDTH);
        }
        for (int i = 0; i < t->count; i++) {
            for (int h = 0; h < HEADS; h++)
                attend(b, u, t, i, h);
            memcpy(u->residual[i], u->input[i], sizeof(Row));
            linear(u->mix[i], *b->out, u->residual[i], WIDTH, WIDTH);
            normalize(&b->feed, u->residual[i], u->normalized[i]);
            memcpy(u->inner[i], b->up_bias, sizeof(b->up_bias));
            linear(u->normalized[i], *b->up, u->inner[i], WIDTH, INNER);
            for (int j = 0; j < INNER; j++)
                if (u->inner[i][j] < 0)
                    u->inner[i][j] = 0;
            float *y = l + 1 < LAYERS ? a->blocks[l + 1].input[i] : a->output[i];
            for (int j = 0; j < WIDTH; j++)
                y[j] = u->residual[i][j] + b->down_bias[j];
            linear(u->inner[i], *b->down, y, INNER, WIDTH);
        }
    }
    for (int k = 0; k < 4; k++) {
        int i = k < 2 ? k : t->active[k - 2];
        float *y = a->readout + k * WIDTH;
        if (i >= 0 && i < t->count)
            normalize(&e->final, a->output[i], y);
        else if (k >= 2)
            memcpy(y, e->empty[k - 2], sizeof(Row));
        else
            memset(y, 0, sizeof(Row));
    }
    memset(output, 0, MEMORY * sizeof(float));
    linear(a->readout, *e->read, output, READOUT, MEMORY);
}

static void attention_backward(const BlockTape *a, const Entities *t, Block *g, int i, const float *dm,
                               Row *dq, Row *dk, Row *dv) {
    for (int h = 0; h < HEADS; h++) {
        const float *weights = a->attention[h][i];
        int first = h * HEAD_SIZE;
        for (int j = 0; j < t->count; j++) {
            // softmax derivative centered on the weighted value
            float ds = 0;
            for (int d = first; d < first + HEAD_SIZE; d++) {
                ds += dm[d] * (a->v[j][d] - a->mix[i][d]);
                dv[j][d] += weights[j] * dm[d];
            }
            ds *= weights[j];
            if (related(t, i, j))
                g->ownership[h] += ds;
            for (int d = first; d < first + HEAD_SIZE; d++) {
                dq[i][d] += 0.25f * ds * a->k[j][d];
                dk[j][d] += 0.25f * ds * a->q[i][d];
            }
        }
    }
}

void encoder_backward(const Encoder *e, const EncoderTape *a, const float *gradient, Encoder *g) {
    const Entities *t = &a->tokens;
    Row dx[TOKENS] = {0};
    float dr[READOUT] = {0};
    linear_backward(a->readout, *e->read, gradient, *g->read, dr, READOUT, MEMORY);
    for (int k = 0; k < 4; k++) {
        int i = k < 2 ? k : t->active[k - 2];
        if (i >= 0 && i < t->count)
            norm_backward(&e->final, &g->final, a->output[i], dr + k * WIDTH, dx[i]);
        else if (k >= 2)
            for (int j = 0; j < WIDTH; j++)
                g->empty[k - 2][j] += dr[k * WIDTH + j];
    }
    for (int l = LAYERS - 1; l >= 0; l--) {
        const Block *b = &e->blocks[l];
        const BlockTape *u = &a->blocks[l];
        Block *gblock = &g->blocks[l];
        Row dq[TOKENS] = {0}, dk[TOKENS] = {0}, dv[TOKENS] = {0};
        for (int i = 0; i < t->count; i++) {
            float di[INNER] = {0};
            Row dn = {0}, dm = {0};
            for (int j = 0; j < WIDTH; j++)
                gblock->down_bias[j] += dx[i][j];
            linear_backward(u->inner[i], *b->down, dx[i], *gblock->down, di, INNER, WIDTH);
            for (int j = 0; j < INNER; j++) {
                if (u->inner[i][j] <= 0)
                    di[j] = 0;
                gblock->up_bias[j] += di[j];
            }
            linear_backward(u->normalized[i], *b->up, di, *gblock->up, dn, WIDTH, INNER);
            norm_backward(&b->feed, &gblock->feed, u->residual[i], dn, dx[i]);
            linear_backward(u->mix[i], *b->out, dx[i], *gblock->out, dm, WIDTH, WIDTH);
            attention_backward(u, t, gblock, i, dm, dq, dk, dv);
        }
        for (int i = 0; i < t->count; i++) {
            Row dn = {0};
            linear_backward(u->norm[i], *b->q, dq[i], *gblock->q, dn, WIDTH, WIDTH);
            linear_backward(u->norm[i], *b->k, dk[i], *gblock->k, dn, WIDTH, WIDTH);
            linear_backward(u->norm[i], *b->v, dv[i], *gblock->v, dn, WIDTH, WIDTH);
            norm_backward(&b->attention, &gblock->attention, u->input[i], dn, dx[i]);
        }
    }
    for (int i = 0; i < t->count; i++) {
        float df[EMBED + DENSE] = {0};
        linear_backward(a->inputs[i], *e->project, dx[i], *g->project, df, EMBED + DENSE, WIDTH);
        for (int k = 0; k < t->rows[i].count; k++)
            for (int j = 0; j < EMBED; j++)
                g->embedding[t->rows[i].categories[k]][j] += df[j];
    }
}
