#define _POSIX_C_SOURCE 200809L

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include "params_io.h"

static char *trim(char *s)
{
    while (isspace((unsigned char)*s)) s++;
    char *end = s + strlen(s);
    while (end > s && isspace((unsigned char)end[-1])) *--end = '\0';
    return s;
}

static void remove_line_ending(char *s)
{
    size_t length = strlen(s);
    while (length > 0 && (s[length - 1] == '\n' || s[length - 1] == '\r')) {
        s[--length] = '\0';
    }
}

static int parse_int(const char *s, int *out)
{
    char *end;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (errno != 0 || end == s || *trim(end) != '\0' || v < INT_MIN || v > INT_MAX) {
        return -1;
    }
    *out = (int)v;
    return 0;
}

static int parse_double(const char *s, double *out)
{
    char *end;
    errno = 0;
    double v = strtod(s, &end);
    if (errno != 0 || end == s || *trim(end) != '\0' || !isfinite(v)) return -1;
    *out = v;
    return 0;
}

static int valid_probability(double x)
{
    return isfinite(x) && x >= 0.0 && x <= 1.0;
}

int hmm_params_alloc(HMMParams *params, int K)
{
    if (params == NULL || K <= 0) return -1;
    memset(params, 0, sizeof(*params));
    params->K = K;
    params->pi = calloc((size_t)K, sizeof(*params->pi));
    params->transition = calloc((size_t)K * (size_t)K, sizeof(*params->transition));
    params->mean = calloc((size_t)K * PARAM_CHANNELS, sizeof(*params->mean));
    params->dispersion = calloc((size_t)K * PARAM_CHANNELS, sizeof(*params->dispersion));
    if (params->pi == NULL || params->transition == NULL ||
        params->mean == NULL || params->dispersion == NULL) {
        free_hmm_params(params);
        return -1;
    }
    return 0;
}

void free_hmm_params(HMMParams *params)
{
    if (params == NULL) return;
    free(params->pi);
    free(params->transition);
    free(params->mean);
    free(params->dispersion);
    memset(params, 0, sizeof(*params));
}

int generate_default_params(int K, HMMParams *params)
{
    if (hmm_params_alloc(params, K) != 0) return -1;
    for (int i = 0; i < K; i++) {
        params->pi[i] = 1.0 / (double)K;
        for (int j = 0; j < K; j++) {
            params->transition[(size_t)i * K + j] =
                (K == 1) ? 1.0 : (i == j ? 0.90 : 0.10 / (double)(K - 1));
        }
        for (int c = 0; c < PARAM_CHANNELS; c++) {
            params->mean[(size_t)i * PARAM_CHANNELS + c] =
                (double)(i + 1) * (double)(c + 1);
            params->dispersion[(size_t)i * PARAM_CHANNELS + c] = 2.0;
        }
    }
    return 0;
}

static int require_rows(const unsigned char *seen, size_t n, const char *what)
{
    for (size_t i = 0; i < n; i++) {
        if (!seen[i]) {
            fprintf(stderr, "ERROR: parameter CSV missing %s entry %zu\n", what, i);
            return -1;
        }
    }
    return 0;
}

int load_params_csv(const char *path, HMMParams *params)
{
    if (params == NULL) return -1;
    FILE *fp = fopen(path, "r");
    if (fp == NULL) {
        fprintf(stderr, "ERROR: cannot open parameter CSV '%s'\n", path);
        return -1;
    }

    char *line = NULL;
    size_t capacity = 0;
    ssize_t line_number = 0;
    if (getline(&line, &capacity, fp) < 0) {
        fprintf(stderr, "ERROR: parameter CSV '%s' is empty\n", path);
        fclose(fp);
        return -1;
    }
    line_number++;
    remove_line_ending(line);
    if (strcmp(line, "kind,index_a,index_b,channel,value1,value2") != 0) {
        fprintf(stderr, "ERROR: invalid parameter header in '%s'\n", path);
        free(line);
        fclose(fp);
        return -1;
    }

    HMMParams parsed = {0};
    int have_states = 0;
    unsigned char *seen_pi = NULL, *seen_transition = NULL, *seen_nb = NULL;
    while (getline(&line, &capacity, fp) >= 0) {
        line_number++;
        char *text = trim(line);
        if (*text == '\0') continue;
        char *fields[6];
        size_t n = 0;
        char *saveptr = NULL;
        for (char *field = strtok_r(text, ",", &saveptr);
             field != NULL && n < 6;
             field = strtok_r(NULL, ",", &saveptr)) {
            fields[n++] = trim(field);
        }
        if (n != 6 || strtok_r(NULL, ",", &saveptr) != NULL) {
            fprintf(stderr, "ERROR: line %zd in '%s' must contain exactly 6 fields\n",
                    line_number, path);
            goto fail;
        }

        int a, b, channel;
        double value1, value2;
        if (parse_int(fields[1], &a) != 0 || parse_int(fields[2], &b) != 0 ||
            parse_int(fields[3], &channel) != 0 ||
            parse_double(fields[4], &value1) != 0 ||
            parse_double(fields[5], &value2) != 0) {
            fprintf(stderr, "ERROR: invalid value on line %zd in '%s'\n", line_number, path);
            goto fail;
        }

        if (strcmp(fields[0], "states") == 0) {
            if (have_states || a < 0 || value1 < 1.0 || value1 > (double)INT_MAX ||
                floor(value1) != value1) {
                fprintf(stderr, "ERROR: invalid or duplicate states row on line %zd\n", line_number);
                goto fail;
            }
            if (hmm_params_alloc(&parsed, (int)value1) != 0) {
                fprintf(stderr, "ERROR: out of memory loading parameters\n");
                goto fail;
            }
            have_states = 1;
            seen_pi = calloc((size_t)parsed.K, 1);
            seen_transition = calloc((size_t)parsed.K * (size_t)parsed.K, 1);
            seen_nb = calloc((size_t)parsed.K * PARAM_CHANNELS, 1);
            if (seen_pi == NULL || seen_transition == NULL || seen_nb == NULL) {
                fprintf(stderr, "ERROR: out of memory loading parameters\n");
                goto fail;
            }
        } else if (strcmp(fields[0], "pi") == 0) {
            if (!have_states || a < 0 || a >= parsed.K || !valid_probability(value1) ||
                seen_pi[a]) {
                fprintf(stderr, "ERROR: invalid pi row on line %zd\n", line_number);
                goto fail;
            }
            parsed.pi[a] = value1;
            seen_pi[a] = 1;
        } else if (strcmp(fields[0], "transition") == 0) {
            size_t index = (size_t)(a < 0 ? 0 : a) * (size_t)parsed.K + (size_t)(b < 0 ? 0 : b);
            if (!have_states || a < 0 || a >= parsed.K || b < 0 || b >= parsed.K ||
                !valid_probability(value1) || seen_transition[index]) {
                fprintf(stderr, "ERROR: invalid transition row on line %zd\n", line_number);
                goto fail;
            }
            parsed.transition[index] = value1;
            seen_transition[index] = 1;
        } else if (strcmp(fields[0], "nb") == 0) {
            size_t index = (size_t)(a < 0 ? 0 : a) * PARAM_CHANNELS + (size_t)(channel < 0 ? 0 : channel);
            if (!have_states || a < 0 || a >= parsed.K || channel < 0 ||
                channel >= PARAM_CHANNELS || value1 <= 0.0 || value2 <= 0.0 ||
                !isfinite(value1) || !isfinite(value2) || seen_nb[index]) {
                fprintf(stderr, "ERROR: invalid nb row on line %zd\n", line_number);
                goto fail;
            }
            parsed.mean[index] = value1;
            parsed.dispersion[index] = value2;
            seen_nb[index] = 1;
        } else {
            fprintf(stderr, "ERROR: unknown parameter kind '%s' on line %zd\n",
                    fields[0], line_number);
            goto fail;
        }
    }

    if (ferror(fp) || !have_states ||
        require_rows(seen_pi, (size_t)parsed.K, "pi") != 0 ||
        require_rows(seen_transition, (size_t)parsed.K * parsed.K, "transition") != 0 ||
        require_rows(seen_nb, (size_t)parsed.K * PARAM_CHANNELS, "nb") != 0) {
        if (!ferror(fp) && !have_states) fprintf(stderr, "ERROR: parameter CSV has no states row\n");
        goto fail;
    }
    for (int i = 0; i < parsed.K; i++) {
        double row_sum = 0.0;
        for (int j = 0; j < parsed.K; j++) row_sum += parsed.transition[(size_t)i * parsed.K + j];
        if (fabs(row_sum - 1.0) > 1e-8) {
            fprintf(stderr, "ERROR: transition row %d probabilities must sum to 1\n", i);
            goto fail;
        }
    }
    double pi_sum = 0.0;
    for (int i = 0; i < parsed.K; i++) pi_sum += parsed.pi[i];
    if (fabs(pi_sum - 1.0) > 1e-8) {
        fprintf(stderr, "ERROR: pi probabilities must sum to 1\n");
        goto fail;
    }

    free(seen_pi);
    free(seen_transition);
    free(seen_nb);
    free(line);
    fclose(fp);
    free_hmm_params(params);
    *params = parsed;
    return 0;

fail:
    free(seen_pi);
    free(seen_transition);
    free(seen_nb);
    free(line);
    fclose(fp);
    free_hmm_params(&parsed);
    return -1;
}

int save_params_csv(const char *path, const HMMParams *params)
{
    if (params == NULL || params->K <= 0 || params->pi == NULL ||
        params->transition == NULL || params->mean == NULL || params->dispersion == NULL) {
        return -1;
    }
    FILE *fp = fopen(path, "w");
    if (fp == NULL) {
        fprintf(stderr, "ERROR: cannot write parameter CSV '%s'\n", path);
        return -1;
    }
    fprintf(fp, "kind,index_a,index_b,channel,value1,value2\n");
    fprintf(fp, "states,0,0,0,%d,0\n", params->K);
    for (int i = 0; i < params->K; i++) {
        fprintf(fp, "pi,%d,0,0,%.17g,0\n", i, params->pi[i]);
    }
    for (int i = 0; i < params->K; i++) {
        for (int j = 0; j < params->K; j++) {
            fprintf(fp, "transition,%d,%d,0,%.17g,0\n",
                    i, j, params->transition[(size_t)i * params->K + j]);
        }
    }
    for (int i = 0; i < params->K; i++) {
        for (int c = 0; c < PARAM_CHANNELS; c++) {
            size_t index = (size_t)i * PARAM_CHANNELS + c;
            fprintf(fp, "nb,%d,0,%d,%.17g,%.17g\n",
                    i, c, params->mean[index], params->dispersion[index]);
        }
    }
    if (fclose(fp) != 0) {
        fprintf(stderr, "ERROR: failed writing parameter CSV '%s'\n", path);
        return -1;
    }
    return 0;
}
