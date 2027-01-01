#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

enum { max_features = 256, penalties = 3, candidates = 6 };

typedef struct {
    double mean[max_features];
    double scale[max_features];
} Normalization;

static double normalize(Normalization *model, double *rows, int count, int stride, int width) {
    double total = 0;
    for (int row = 0; row < count; row++) total += rows[row * stride];
    if (!(total > 0) || !isfinite(total)) return 0;
    for (int row = 0; row < count; row++) {
        const double *sample = rows + row * stride;
        for (int column = 0; column < width; column++) {
            double value = sample[column + 3];
            model->mean[column] += sample[0] * value / total;
            model->scale[column] += sample[0] * value * value / total;
        }
    }
    for (int column = 0; column < width; column++) {
        double mean = model->mean[column];
        model->scale[column] = 1 / sqrt(fmax(0.01, model->scale[column] - mean * mean));
    }
    for (int row = 0; row < count; row++) {
        double *inputs = rows + row * stride + 3;
        for (int column = 0; column < width; column++) {
            double centered = inputs[column] - model->mean[column];
            inputs[column] = fmax(-4, fmin(4, centered * model->scale[column]));
        }
    }
    return total;
}

static int optimize(double *coefficients, const double *rows, int count, int stride, int width,
                    double penalty, double total, int paired) {
    for (int step = 0; step < 60; step++) {
        double gradient[max_features + 1];
        for (int column = 0; column <= width; column++)
            gradient[column] = penalty * coefficients[column];
        for (int row = 0; row < count; row++) {
            const double *sample = rows + row * stride;
            const double *inputs = sample + 3;
            double residual = 0;
            for (int column = 0; column < width; column++)
                residual += inputs[column] * coefficients[column];
            residual += coefficients[width];
            double probability = 1 / (1 + exp(-(sample[2] + residual)));
            double error = sample[0] * (probability - sample[1]) / total;
            for (int column = 0; column < width; column++) gradient[column] += error * inputs[column];
            if (!paired) gradient[width] += error;
        }
        for (int column = 0; column <= width; column++) coefficients[column] -= 0.15 * gradient[column];
    }
    for (int column = 0; column <= width; column++)
        if (!isfinite(coefficients[column])) return 0;
    return 1;
}

static void vector(const double *values, int length) {
    putchar('[');
    for (int index = 0; index < length; index++) printf("%s%.17g", index ? "," : "", values[index]);
    putchar(']');
}

int main(int argc, char **argv) {
    int paired = argc == 2 && strcmp(argv[1], "--paired") == 0;
    if (argc != 1 && !paired) return 1;
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
#endif
    int header[3];
    if (fread(header, sizeof(int), 3, stdin) != 3) return 1;
    int count = header[0], baseline = header[1], width = header[2];
    if (count < 1 || baseline < 1 || baseline > width || width > max_features ||
        count > 16000000 / (width + 3)) return 1;
    size_t length = (size_t) count * (width + 3);
    double *rows = malloc(length * sizeof(double));
    if (!rows) return 1;
    int valid = fread(rows, sizeof(double), length, stdin) == length && getchar() == EOF;
    for (size_t index = 0; valid && index < length; index++)
        if (!isfinite(rows[index]) || (index % (width + 3) == 0 && rows[index] < 0)) valid = 0;
    if (!valid || (paired && count % 2)) { free(rows); return 1; }
    int stride = width + 3;
    for (int row = 0; row < count; row++) {
        double target = rows[row * stride + 1];
        if (target < 0 || target > 1) { free(rows); return 1; }
    }
    const double penalty[] = {0.05, 0.3, 1};
    Normalization features = {0};
    double total = normalize(&features, rows, count, width + 3, width);
    if (!total) { free(rows); return 1; }
    if (paired) {
        for (int row = 0; row < count; row += 2) {
            double *first = rows + row * stride;
            double *second = first + stride;
            if (first[0] != second[0] || fabs(first[1] + second[1] - 1) > 1e-10) {
                free(rows);
                return 1;
            }
            for (int column = 2; column < stride; column++) {
                first[column] -= second[column];
                second[column] = -first[column];
            }
        }
    }
    double coefficients[candidates][max_features + 1] = {0};
    #pragma omp parallel for reduction(&:valid)
    for (int index = 0; index < candidates; index++)
        valid &= optimize(coefficients[index], rows, count, width + 3, index < penalties ? baseline : width,
                          penalty[index % penalties], total, paired);
    free(rows);
    if (!valid) return 1;
    for (int index = 0; index < candidates; index++) {
        int columns = index < penalties ? baseline : width;
        printf("%s{\"kind\":\"%s\",\"penalty\":%.17g,\"mean\":", index ? "," : "[",
               index < penalties ? "refit" : "matchup", penalty[index % penalties]);
        vector(features.mean, columns);
        printf(",\"scale\":");
        vector(features.scale, columns);
        printf(",\"coefficients\":");
        vector(coefficients[index], columns + 1);
        putchar('}');
    }
    puts("]");
    return 0;
}
