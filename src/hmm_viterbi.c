#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "hmm_forward.h"
#include "hmm_viterbi.h"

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

void free_hmm_viterbi_result(HMMViterbiResult *result)
{
    if (result == NULL) return;
    if (result->path != NULL) {
        for (size_t i = 0; i < result->n_sequences; i++) free(result->path[i]);
    }
    free(result->path);
    free(result->best_path_log_prob);
    result->n_sequences = 0;
    result->K = 0;
    result->path = NULL;
    result->best_path_log_prob = NULL;
}

int hmm_viterbi(const ObservationData *observations,
                const HMMParams *params,
                HMMViterbiResult *result)
{
    if (observations == NULL || result == NULL || !params_are_valid(params)) {
        fprintf(stderr, "ERROR: invalid observations, result, or HMM parameters\n");
        return -1;
    }

    HMMViterbiResult computed = {0};
    computed.n_sequences = observations->n_sequences;
    computed.K = params->K;
    computed.path = calloc(computed.n_sequences, sizeof(*computed.path));
    computed.best_path_log_prob =
        calloc(computed.n_sequences, sizeof(*computed.best_path_log_prob));
    if ((computed.path == NULL || computed.best_path_log_prob == NULL) &&
        computed.n_sequences != 0) {
        fprintf(stderr, "ERROR: out of memory allocating Viterbi results\n");
        free_hmm_viterbi_result(&computed);
        return -1;
    }

    int K = params->K;
    double *delta = malloc((size_t)K * sizeof(*delta));
    int *psi = NULL;
    if (delta == NULL) {
        fprintf(stderr, "ERROR: out of memory allocating Viterbi workspace\n");
        free_hmm_viterbi_result(&computed);
        return -1;
    }

    for (size_t s = 0; s < observations->n_sequences; s++) {
        const ObservationSequence *sequence = &observations->sequences[s];
        if (sequence->length == 0 ||
            sequence->length > SIZE_MAX / (size_t)K ||
            sequence->length > SIZE_MAX / sizeof(*computed.path[s])) {
            fprintf(stderr, "ERROR: invalid or oversized sequence %d\n",
                    sequence->sequence_id);
            free(delta);
            free(psi);
            free_hmm_viterbi_result(&computed);
            return -1;
        }

        computed.path[s] = malloc(sequence->length * sizeof(*computed.path[s]));
        psi = malloc(sequence->length * (size_t)K * sizeof(*psi));
        if (computed.path[s] == NULL || psi == NULL) {
            fprintf(stderr, "ERROR: out of memory for sequence %d\n",
                    sequence->sequence_id);
            free(delta);
            free(psi);
            free_hmm_viterbi_result(&computed);
            return -1;
        }

        for (int state = 0; state < K; state++) {
            double log_pi = params->pi[state] > 0.0 ? log(params->pi[state]) : -INFINITY;
            delta[state] = log_pi +
                           hmm_log_emission(&sequence->rows[0], params, state);
            psi[state] = 0;
        }

        for (size_t t = 1; t < sequence->length; t++) {
            for (int state = 0; state < K; state++) {
                double best = -INFINITY;
                int best_previous = 0;
                for (int previous = 0; previous < K; previous++) {
                    double transition = params->transition[(size_t)previous * K + state];
                    double candidate = delta[previous] +
                                       (transition > 0.0 ? log(transition) : -INFINITY);
                    if (candidate > best) {
                        best = candidate;
                        best_previous = previous;
                    }
                }
                double emission = hmm_log_emission(&sequence->rows[t], params, state);
                delta[state] = best + emission;
                psi[t * (size_t)K + state] = best_previous;
            }
        }

        double best_path_log_prob = delta[0];
        int final_state = 0;
        for (int state = 1; state < K; state++) {
            if (delta[state] > best_path_log_prob) {
                best_path_log_prob = delta[state];
                final_state = state;
            }
        }
        if (!isfinite(best_path_log_prob)) {
            fprintf(stderr, "ERROR: non-finite Viterbi log probability for sequence %d\n",
                    sequence->sequence_id);
            free(delta);
            free(psi);
            free_hmm_viterbi_result(&computed);
            return -1;
        }

        computed.best_path_log_prob[s] = best_path_log_prob;
        computed.path[s][sequence->length - 1] = final_state;
        for (size_t t = sequence->length - 1; t > 0; t--) {
            int state = computed.path[s][t];
            computed.path[s][t - 1] = psi[t * (size_t)K + state];
        }
        free(psi);
        psi = NULL;
    }

    free(delta);
    free(psi);
    free_hmm_viterbi_result(result);
    *result = computed;
    return 0;
}
