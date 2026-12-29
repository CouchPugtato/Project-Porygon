#include <math.h>
#include <stdio.h>

typedef struct {
    double damage[2], danger, exposure, priority, support, ally;
    int protect, redirect, switch_in, tera, helping;
} Action;

static int read_action(Action *action) {
    return scanf("%lf%lf%lf%lf%lf%lf%lf%d%d%d%d%d", &action->damage[0], &action->damage[1],
        &action->danger, &action->exposure, &action->priority, &action->support, &action->ally,
        &action->protect, &action->redirect, &action->switch_in, &action->tera, &action->helping) == 12;
}

static int score_pairs(int count, const double health[2]) {
    for (int index = 0; index < count; index++) {
        Action pair[2];
        if (!read_action(&pair[0]) || !read_action(&pair[1])) return 1;
        double score = 0;
        int knocked = 0, focus = 0;
        for (int target = 0; target < 2; target++) {
            if (health[target] <= 0) continue;
            double damage = 0;
            for (int slot = 0; slot < 2; slot++) {
                double hit = pair[slot].damage[target] * (pair[1 - slot].helping ? 1.5 : 1);
                damage += hit;
                if (hit >= health[target]) score += pair[slot].priority * 0.22;
            }
            score += fmin(damage, health[target]);
            if (damage >= health[target]) {
                knocked++;
                if (pair[0].damage[target] > 0 && pair[1].damage[target] > 0) focus++;
            }
        }
        score += 0.62 * knocked + 0.25 * (knocked == 2);
        for (int slot = 0; slot < 2; slot++) {
            const Action *action = &pair[slot], *partner = &pair[1 - slot];
            double saved = action->danger - action->exposure;
            score += action->support + 0.55 * saved - 0.12 * action->tera - 0.09 * action->switch_in;
            if (action->redirect && !partner->protect) score += 0.45 * partner->exposure;
            if (!partner->protect) score -= action->ally;
        }
        if (pair[0].protect && pair[1].protect) score -= 1.0;
        if (!isfinite(score)) return 1;
        printf("%.9g %d %d\n", score, knocked, focus);
    }
    return 0;
}

int main(void) {
    int count;
    double health[2];
    for (;;) {
        int fields = scanf("%d%lf%lf", &count, &health[0], &health[1]);
        if (fields == EOF) return 0;
        if (fields != 3 || count < 1 || count > 65536 || score_pairs(count, health)) return 1;
        if (fflush(stdout)) return 1;
    }
}
