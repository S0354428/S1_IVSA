#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include "hmm_forward.h"
#include "nbinom.h"

static double logsumexp(const double *values, int n)
{
    double maximum = -INFINITY;
    for (int i = 0; i < n; i++) {
        if (values[i] > maximum) maximum = values[i];
    }
    if (!isfinite(maximum)) return maximum;
    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += exp(values[i] - maximum);
    return maximum + log(sum);
}

static int params_are_valid(const HMMParams *params)
{
    if (params == NULL || params->K <= 0 || params->pi == NULL ||
        params->transition == NULL || params->mean == NULL || params->dispersion == NULL) {
        return 0;
    }
    for (int i = 0; i < params->K; i++) {
        if (params->pi[i] < 0.0 || !isfinite(params->pi[i])) return 0;
        for (int j = 0; j < params->K; j++) {
            double p = params->transition[(size_t)i * params->K + j];
            if (p < 0.0 || !isfinite(p)) return 0;
        }
        for (int c = 0; c < PARAM_CHANNELS; c++) {
            size_t index = (size_t)i * PARAM_CHANNELS + c;
            if (params->mean[index] <= 0.0 || params->dispersion[index] <= 0.0 ||
                !isfinite(params->mean[index]) || !isfinite(params->dispersion[index])) {
                return 0;
            }
        }
    }
    return 1;
}

double hmm_log_emission(const Observation *observation,
                        const HMMParams *params,
                        int state)
{
    double result = 0.0;
    for (int c = 0; c < PARAM_CHANNELS; c++) {
        size_t index = (size_t)state * PARAM_CHANNELS + c;
        result += nb_log_pmf(observation->counts[c],
                             params->mean[index], params->dispersion[index]);
    }
    /* Channel independence is the v1 simplification; exposure_fraction is
       intentionally inert and is preserved only in the input representation. */
    return result;
}

void free_hmm_result(HMMResult *result)
{
    if (result == NULL) return;
    if (result->logalpha != NULL) {
        for (size_t i = 0; i < result->n_sequences; i++) free(result->logalpha[i]);
    }
    free(result->logalpha);
    free(result->loglik);
    result->n_sequences = 0;
    result->logalpha = NULL;
    result->loglik = NULL;
}

int hmm_forward(const ObservationData *observations,
                const HMMParams *params,
                HMMResult *result)
{
    if (observations == NULL || result == NULL || !params_are_valid(params)) {
        fprintf(stderr, "ERROR: invalid observations, result, or HMM parameters\n");
        return -1;
    }
    HMMResult computed = {0};
    computed.n_sequences = observations->n_sequences;
    computed.logalpha = calloc(computed.n_sequences, sizeof(*computed.logalpha));
    computed.loglik = calloc(computed.n_sequences, sizeof(*computed.loglik));
    if (computed.logalpha == NULL || computed.loglik == NULL) {
        fprintf(stderr, "ERROR: out of memory allocating forward results\n");
        free_hmm_result(&computed);
        return -1;
    }

    int K = params->K;
    double *work = malloc((size_t)K * sizeof(*work));
    if (work == NULL) {
        fprintf(stderr, "ERROR: out of memory allocating forward workspace\n");
        free_hmm_result(&computed);
        return -1;
    }

    for (size_t s = 0; s < observations->n_sequences; s++) {
        const ObservationSequence *sequence = &observations->sequences[s];
        if (sequence->length == 0 || sequence->length > SIZE_MAX / (size_t)K) {
            fprintf(stderr, "ERROR: invalid or oversized sequence %d\n", sequence->sequence_id);
            free(work);
            free_hmm_result(&computed);
            return -1;
        }
        computed.logalpha[s] = malloc(sequence->length * (size_t)K * sizeof(double));
        if (computed.logalpha[s] == NULL) {
            fprintf(stderr, "ERROR: out of memory for sequence %d\n", sequence->sequence_id);
            free(work);
            free_hmm_result(&computed);
            return -1;
        }

        for (int state = 0; state < K; state++) {
            double log_pi = params->pi[state] > 0.0 ? log(params->pi[state]) : -INFINITY;
            computed.logalpha[s][state] =
                log_pi + hmm_log_emission(&sequence->rows[0], params, state);
        }
        for (size_t t = 1; t < sequence->length; t++) {
            for (int state = 0; state < K; state++) {
                for (int previous = 0; previous < K; previous++) {
                    double transition = params->transition[(size_t)previous * K + state];
                    work[previous] = computed.logalpha[s][(t - 1) * (size_t)K + previous] +
                                     (transition > 0.0 ? log(transition) : -INFINITY);
                }
                computed.logalpha[s][t * (size_t)K + state] =
                    logsumexp(work, K) +
                    hmm_log_emission(&sequence->rows[t], params, state);
            }
        }
        computed.loglik[s] =
            logsumexp(&computed.logalpha[s][(sequence->length - 1) * (size_t)K], K);
    }
    free(work);
    free_hmm_result(result);
    *result = computed;
    return 0;
}
