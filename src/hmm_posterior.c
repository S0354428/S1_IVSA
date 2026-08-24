#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "hmm_posterior.h"

static double logsumexp(const double *values, size_t n)
{
    double maximum = -INFINITY;
    for (size_t i = 0; i < n; i++) {
        if (values[i] > maximum) maximum = values[i];
    }
    if (!isfinite(maximum)) return maximum;

    double sum = 0.0;
    for (size_t i = 0; i < n; i++) sum += exp(values[i] - maximum);
    return maximum + log(sum);
}

void free_hmm_posterior_result(HMMPosteriorResult *result)
{
    if (result == NULL) return;
    if (result->loggamma != NULL) {
        for (size_t i = 0; i < result->n_sequences; i++) free(result->loggamma[i]);
    }
    if (result->logxi != NULL) {
        for (size_t i = 0; i < result->n_sequences; i++) free(result->logxi[i]);
    }
    free(result->loggamma);
    free(result->logxi);
    result->n_sequences = 0;
    result->K = 0;
    result->loggamma = NULL;
    result->logxi = NULL;
}

int hmm_posterior(const ObservationData *observations,
                  const HMMParams *params,
                  const HMMResult *forward,
                  const HMMBackwardResult *backward,
                  HMMPosteriorResult *result)
{
    if (observations == NULL || params == NULL || forward == NULL || backward == NULL ||
        result == NULL || forward->n_sequences != observations->n_sequences ||
        backward->n_sequences != observations->n_sequences ||
        forward->logalpha == NULL || forward->loglik == NULL ||
        backward->logbeta == NULL || params->K <= 0) {
        fprintf(stderr, "ERROR: invalid inputs for posterior computation\n");
        return -1;
    }

    HMMPosteriorResult computed = {0};
    computed.n_sequences = observations->n_sequences;
    computed.K = params->K;
    computed.loggamma = calloc(computed.n_sequences, sizeof(*computed.loggamma));
    computed.logxi = calloc(computed.n_sequences, sizeof(*computed.logxi));
    if ((computed.loggamma == NULL || computed.logxi == NULL) && computed.n_sequences != 0) {
        fprintf(stderr, "ERROR: out of memory allocating posterior results\n");
        free_hmm_posterior_result(&computed);
        return -1;
    }

    int K = params->K;
    double *work = malloc((size_t)K * (size_t)K * sizeof(*work));
    if (work == NULL) {
        fprintf(stderr, "ERROR: out of memory allocating posterior workspace\n");
        free_hmm_posterior_result(&computed);
        return -1;
    }

    for (size_t s = 0; s < observations->n_sequences; s++) {
        const ObservationSequence *sequence = &observations->sequences[s];
        double max_likelihood_error = 0.0;
        if (sequence->length == 0 ||
            sequence->length > SIZE_MAX / (size_t)K ||
            sequence->length - 1 > SIZE_MAX / ((size_t)K * (size_t)K)) {
            fprintf(stderr, "ERROR: invalid or oversized sequence %d\n", sequence->sequence_id);
            free(work);
            free_hmm_posterior_result(&computed);
            return -1;
        }

        computed.loggamma[s] = malloc(sequence->length * (size_t)K * sizeof(double));
        size_t xi_length = (sequence->length - 1) * (size_t)K * (size_t)K;
        computed.logxi[s] = xi_length == 0 ? NULL : malloc(xi_length * sizeof(double));
        if (computed.loggamma[s] == NULL || (xi_length != 0 && computed.logxi[s] == NULL)) {
            fprintf(stderr, "ERROR: out of memory for sequence %d\n", sequence->sequence_id);
            free(work);
            free_hmm_posterior_result(&computed);
            return -1;
        }

        for (size_t t = 0; t < sequence->length; t++) {
            for (int state = 0; state < K; state++) {
                work[state] = forward->logalpha[s][t * (size_t)K + state] +
                              backward->logbeta[s][t * (size_t)K + state];
            }
            double normalization = logsumexp(work, (size_t)K);
            if (!isfinite(normalization) ||
                !isfinite(forward->loglik[s]) ||
                fabs(normalization - forward->loglik[s]) > 1e-6) {
                fprintf(stderr,
                        "ERROR: alpha/beta likelihood mismatch for sequence %d at step %d "
                        "(%.17g vs %.17g)\n",
                        sequence->sequence_id, sequence->rows[t].step_index,
                        normalization, forward->loglik[s]);
                free(work);
                free_hmm_posterior_result(&computed);
                return -1;
            }
            double likelihood_error = fabs(normalization - forward->loglik[s]);
            if (likelihood_error > max_likelihood_error) {
                max_likelihood_error = likelihood_error;
            }
            for (int state = 0; state < K; state++) {
                computed.loggamma[s][t * (size_t)K + state] = work[state] - normalization;
            }
        }
        fprintf(stderr,
                "Posterior consistency check: sequence %d passed; "
                "max gamma normalization error %.3g\n",
                sequence->sequence_id, max_likelihood_error);

        for (size_t t = 0; t + 1 < sequence->length; t++) {
            for (int state = 0; state < K; state++) {
                for (int next = 0; next < K; next++) {
                    size_t pair = (size_t)state * (size_t)K + (size_t)next;
                    double transition = params->transition[(size_t)state * K + next];
                    work[pair] =
                        forward->logalpha[s][t * (size_t)K + state] +
                        (transition > 0.0 ? log(transition) : -INFINITY) +
                        hmm_log_emission(&sequence->rows[t + 1], params, next) +
                        backward->logbeta[s][(t + 1) * (size_t)K + next];
                }
            }
            double normalization = logsumexp(work, (size_t)K * (size_t)K);
            if (!isfinite(normalization)) {
                fprintf(stderr,
                        "ERROR: non-finite xi normalization for sequence %d at step %d\n",
                        sequence->sequence_id, sequence->rows[t].step_index);
                free(work);
                free_hmm_posterior_result(&computed);
                return -1;
            }
            for (size_t pair = 0; pair < (size_t)K * (size_t)K; pair++) {
                computed.logxi[s][t * (size_t)K * (size_t)K + pair] =
                    work[pair] - normalization;
            }
        }
    }

    free(work);
    free_hmm_posterior_result(result);
    *result = computed;
    return 0;
}
