#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "hmm_backward.h"
#include "hmm_forward.h"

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
            double transition = params->transition[(size_t)i * params->K + j];
            if (transition < 0.0 || !isfinite(transition)) return 0;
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

void free_hmm_backward_result(HMMBackwardResult *result)
{
    if (result == NULL) return;
    if (result->logbeta != NULL) {
        for (size_t i = 0; i < result->n_sequences; i++) free(result->logbeta[i]);
    }
    free(result->logbeta);
    result->n_sequences = 0;
    result->logbeta = NULL;
}

int hmm_backward(const ObservationData *observations,
                 const HMMParams *params,
                 HMMBackwardResult *result)
{
    if (observations == NULL || result == NULL || !params_are_valid(params)) {
        fprintf(stderr, "ERROR: invalid observations, result, or HMM parameters\n");
        return -1;
    }

    HMMBackwardResult computed = {0};
    computed.n_sequences = observations->n_sequences;
    computed.logbeta = calloc(computed.n_sequences, sizeof(*computed.logbeta));
    if (computed.logbeta == NULL && computed.n_sequences != 0) {
        fprintf(stderr, "ERROR: out of memory allocating backward results\n");
        return -1;
    }

    int K = params->K;
    double *work = malloc((size_t)K * sizeof(*work));
    if (work == NULL) {
        fprintf(stderr, "ERROR: out of memory allocating backward workspace\n");
        free_hmm_backward_result(&computed);
        return -1;
    }

    for (size_t s = 0; s < observations->n_sequences; s++) {
        const ObservationSequence *sequence = &observations->sequences[s];
        if (sequence->length == 0 || sequence->length > SIZE_MAX / (size_t)K) {
            fprintf(stderr, "ERROR: invalid or oversized sequence %d\n", sequence->sequence_id);
            free(work);
            free_hmm_backward_result(&computed);
            return -1;
        }
        computed.logbeta[s] = malloc(sequence->length * (size_t)K * sizeof(double));
        if (computed.logbeta[s] == NULL) {
            fprintf(stderr, "ERROR: out of memory for sequence %d\n", sequence->sequence_id);
            free(work);
            free_hmm_backward_result(&computed);
            return -1;
        }

        size_t last = (sequence->length - 1) * (size_t)K;
        for (int state = 0; state < K; state++) computed.logbeta[s][last + state] = 0.0;

        for (size_t t = sequence->length - 1; t-- > 0;) {
            for (int state = 0; state < K; state++) {
                for (int next = 0; next < K; next++) {
                    double transition = params->transition[(size_t)state * K + next];
                    work[next] = (transition > 0.0 ? log(transition) : -INFINITY) +
                                 hmm_log_emission(&sequence->rows[t + 1], params, next) +
                                 computed.logbeta[s][(t + 1) * (size_t)K + next];
                }
                computed.logbeta[s][t * (size_t)K + state] = logsumexp(work, K);
            }
        }
    }

    free(work);
    free_hmm_backward_result(result);
    *result = computed;
    return 0;
}
