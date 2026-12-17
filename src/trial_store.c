#include "trial_store.h"
#include "artifact_io.h"
#include <stdlib.h>
#include <string.h>

typedef struct {
    char magic[8];
    unsigned width, heads, layers, memory, tokens, outputs, flat, observation, decoder, objective;
    uint64_t bytes;
} Layout;

static const Layout layout = {"PGENT01", WIDTH, HEADS, LAYERS, MEMORY, TOKENS, OUTPUTS, OBSERVATION_FLAT_SIZE,
                              1,         1,     1,     0};

static int publish(const char *path, const void *parts[], const size_t sizes[], int count) {
    char tmp[1024];
    if (strlen(path) + 5 >= sizeof(tmp))
        return 0;
    snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    FILE *file = fopen(tmp, "wb");
    if (!file)
        return 0;
    int ok = 1;
    for (int i = 0; i < count; i++)
        if (fwrite(parts[i], 1, sizes[i], file) != sizes[i])
            ok = 0;
    ok = artifact_finish_file(file) && ok;
    if (ok && artifact_publish_file(tmp, path))
        return 1;
    remove(tmp);
    return 0;
}

static uint64_t checksum(const Trial *m, Identity id) {
    id.fingerprint = 0;
    uint64_t h = artifact_fingerprint_bytes(0, &id, sizeof(id));
    if (m->variant) h = artifact_fingerprint_bytes(h,&m->variant,sizeof(m->variant));
    h = artifact_fingerprint_bytes(h, m->w, m->bytes);
    h = artifact_fingerprint_bytes(h, m->first, m->bytes);
    return artifact_fingerprint_bytes(h, m->second, m->bytes);
}

int save_trial(const Trial *m, const char *path, const char *contract) {
    if (strlen(contract) != 64 || !m->first || !m->second)
        return 0;
    Layout header = layout;
    header.decoder += m->variant;
    header.bytes = m->bytes;
    Identity id;
    memset(&id, 0, sizeof(id));
    id.family = m->family;
    id.seed = m->seed;
    id.updates = m->updates;
    id.consumed = m->consumed;
    memcpy(id.contract, contract, 64);
    id.fingerprint = checksum(m, id);
    const void *parts[] = {&header, &id, m->w, m->first, m->second};
    size_t sizes[] = {sizeof(header), sizeof(id), m->bytes, m->bytes, m->bytes};
    return publish(path, parts, sizes, 5);
}

int load_trial(Trial *m, const char *path, Identity *id, int training) {
    FILE *file = fopen(path, "rb");
    if (!file)
        return 0;
    Layout header = {0}, expected = layout;
    int ok = fread(&header, sizeof(header), 1, file) == 1 && fread(id, sizeof(*id), 1, file) == 1;
    expected.decoder = header.decoder;
    ok = ok && header.decoder >= 1 && header.decoder <= 4 &&
             !id->contract[64] && !memcmp(&header, &expected, offsetof(Layout, bytes)) &&
             trial_allocate(m, id->family, id->seed, 1);
    if (ok) {
        ok = trial_extend(m,header.decoder-1) && header.bytes == m->bytes && fread(m->w, m->bytes, 1, file) == 1 &&
             fread(m->first, m->bytes, 1, file) == 1 && fread(m->second, m->bytes, 1, file) == 1 &&
             fgetc(file) == EOF && !ferror(file) && checksum(m, *id) == id->fingerprint;
        m->updates = id->updates;
        m->consumed = id->consumed;
        if (!training) {
            free(m->grad);
            free(m->first);
            free(m->second);
            m->grad = m->first = m->second = NULL;
        }
        if (!ok)
            trial_free(m);
    }
    fclose(file);
    return ok;
}

int save_trajectory(const Trajectory *t, const char *path) {
    if (t->count <= 0 || t->count > MAX_STEPS)
        return 0;
    size_t size = offsetof(Trajectory, steps) + t->count * sizeof(Decision);
    uint64_t hash = artifact_fingerprint_bytes(0, t, size);
    const void *parts[] = {"PGSEQ01", &hash, t};
    size_t sizes[] = {8, sizeof(hash), size};
    return publish(path, parts, sizes, 3);
}

int load_trajectory(Trajectory *t, const char *path, const Identity *expected) {
    FILE *file = fopen(path, "rb");
    if (!file)
        return 0;
    uint64_t hash;
    char magic[8];
    size_t header = offsetof(Trajectory, steps);
    int ok = fread(magic, 8, 1, file) == 1 && !memcmp(magic, "PGSEQ01", 8) &&
             fread(&hash, sizeof(hash), 1, file) == 1 && fread(t, header, 1, file) == 1 &&
             !memcmp(&t->policy, expected, sizeof(*expected)) && t->count > 0 && t->count <= MAX_STEPS &&
             fread(t->steps, sizeof(Decision), t->count, file) == (size_t)t->count && fgetc(file) == EOF &&
             !ferror(file) && hash == artifact_fingerprint_bytes(0, t, header + t->count * sizeof(Decision));
    fclose(file);
    return ok;
}
