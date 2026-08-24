#define _POSIX_C_SOURCE 200809L

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "hmm_baumwelch.h"
#include "hmm_backward.h"
#include "hmm_forward.h"
#include "hmm_posterior.h"

static const double MIN_USAGE = 1e-12;
static const double MIN_MEAN = 1e-9;
static const char *CHANNEL_NAMES[PARAM_CHANNELS] = {
    "infusions", "active", "inactive"
};

static double elapsed_seconds(const struct timespec *start,
                              const struct timespec *end)
{
    return (double)(end->tv_sec - start->tv_sec) +
           (double)(end->tv_nsec - start->tv_nsec) / 1e9;
}

static int params_valid(const HMMParams *params)
{
    if (params == NULL || params->K <= 0 || params->pi == NULL ||
        params->transition == NULL || params->mean == NULL ||
        params->dispersion == NULL) {
        return 0;
    }
    for (int i = 0; i < params->K; i++) {
        if (!isfinite(params->pi[i]) || params->pi[i] < 0.0) return 0;
        for (int j = 0; j < params->K; j++) {
            double value = params->transition[(size_t)i * params->K + j];
            if (!isfinite(value) || value < 0.0) return 0;
        }
        for (int c = 0; c < PARAM_CHANNELS; c++) {
            size_t index = (size_t)i * PARAM_CHANNELS + c;
            if (!isfinite(params->mean[index]) || params->mean[index] <= 0.0 ||
                !isfinite(params->dispersion[index]) ||
                params->dispersion[index] <= 0.0) {
                return 0;
            }
        }
    }
    return 1;
}

static double total_loglik(const HMMResult *forward)
{
    double total = 0.0;
    for (size_t s = 0; s < forward->n_sequences; s++) {
        if (!isfinite(forward->loglik[s])) return -INFINITY;
        total += forward->loglik[s];
    }
    return total;
}

static void normalize_probabilities(double *values, int n)
{
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        if (!isfinite(values[i]) || values[i] < 0.0) values[i] = 0.0;
        sum += values[i];
    }
    if (!isfinite(sum) || sum <= 0.0) {
        for (int i = 0; i < n; i++) values[i] = 1.0 / (double)n;
        return;
    }
    for (int i = 0; i < n; i++) values[i] /= sum;
}

static void restore_params(HMMParams *params, const double *pi,
                           const double *transition, const double *mean,
                           const double *dispersion)
{
    size_t k = (size_t)params->K;
    memcpy(params->pi, pi, k * sizeof(*pi));
    memcpy(params->transition, transition, k * k * sizeof(*transition));
    memcpy(params->mean, mean, k * PARAM_CHANNELS * sizeof(*mean));
    memcpy(params->dispersion, dispersion, k * PARAM_CHANNELS * sizeof(*dispersion));
}

void free_hmm_baumwelch_result(HMMBaumWelchResult *result)
{
    if (result == NULL) return;
    free(result->loglik_history);
    memset(result, 0, sizeof(*result));
}

const char *hmm_baumwelch_stop_reason_name(HMMBaumWelchStopReason reason)
{
    switch (reason) {
    case HMM_BW_CONVERGED_IMPROVEMENT:
        return "improvement below tolerance";
    case HMM_BW_STOP_LIKELIHOOD_DECREASE:
        return "likelihood decrease";
    case HMM_BW_STOP_MAX_ITERATIONS:
        return "maximum iterations";
    default:
        return "unknown";
    }
}

int hmm_baumwelch_train(const ObservationData *observations,
                        HMMParams *params,
                        int max_iterations,
                        double tolerance,
                        HMMBaumWelchResult *result)
{
    if (observations == NULL || params == NULL || result == NULL ||
        observations->n_sequences == 0 || observations->sequences == NULL ||
        max_iterations < 1 || !isfinite(tolerance) || tolerance < 0.0 ||
        !params_valid(params)) {
        fprintf(stderr, "ERROR: invalid inputs for Baum-Welch training\n");
        return -1;
    }

    size_t k = (size_t)params->K;
    if (k > SIZE_MAX / k || k * k > SIZE_MAX / sizeof(double) ||
        k * PARAM_CHANNELS > SIZE_MAX / sizeof(double) ||
        (size_t)max_iterations == SIZE_MAX) {
        fprintf(stderr, "ERROR: Baum-Welch dimensions are too large\n");
        return -1;
    }

    HMMBaumWelchResult computed = {0};
    computed.loglik_history = calloc((size_t)max_iterations + 1,
                                      sizeof(*computed.loglik_history));
    double *old_pi = malloc(k * sizeof(*old_pi));
    double *old_transition = malloc(k * k * sizeof(*old_transition));
    double *old_mean = malloc(k * PARAM_CHANNELS * sizeof(*old_mean));
    double *old_dispersion = malloc(k * PARAM_CHANNELS * sizeof(*old_dispersion));
    double *usage = calloc(k, sizeof(*usage));
    double *first_gamma = calloc(k, sizeof(*first_gamma));
    double *transition_sum = calloc(k * k, sizeof(*transition_sum));
    double *transition_den = calloc(k, sizeof(*transition_den));
    double *weighted_sum = calloc(k * PARAM_CHANNELS, sizeof(*weighted_sum));
    double *weighted_square = calloc(k * PARAM_CHANNELS, sizeof(*weighted_square));
    unsigned char *final_dispersion_fallback =
        calloc(k * PARAM_CHANNELS, sizeof(*final_dispersion_fallback));
    if (computed.loglik_history == NULL || old_pi == NULL ||
        old_transition == NULL || old_mean == NULL || old_dispersion == NULL ||
        usage == NULL || first_gamma == NULL || transition_sum == NULL ||
        transition_den == NULL || weighted_sum == NULL || weighted_square == NULL ||
        final_dispersion_fallback == NULL) {
        fprintf(stderr, "ERROR: out of memory allocating Baum-Welch workspace\n");
        free(old_pi);
        free(old_transition);
        free(old_mean);
        free(old_dispersion);
        free(usage);
        free(first_gamma);
        free(transition_sum);
        free(transition_den);
        free(weighted_sum);
        free(weighted_square);
        free(final_dispersion_fallback);
        free_hmm_baumwelch_result(&computed);
        return -1;
    }

    struct timespec started, finished;
    clock_gettime(CLOCK_MONOTONIC, &started);

    HMMResult current = {0};
    if (hmm_forward(observations, params, &current) != 0 ||
        !isfinite(total_loglik(&current))) {
        fprintf(stderr, "ERROR: initial Baum-Welch likelihood is not finite\n");
        free_hmm_result(&current);
        goto fail;
    }
    computed.loglik_history[0] = total_loglik(&current);

    for (int iteration = 1; iteration <= max_iterations; iteration++) {
        HMMBackwardResult backward = {0};
        HMMPosteriorResult posterior = {0};
        if (hmm_backward(observations, params, &backward) != 0 ||
            hmm_posterior(observations, params, &current, &backward, &posterior) != 0) {
            free_hmm_backward_result(&backward);
            free_hmm_posterior_result(&posterior);
            free_hmm_result(&current);
            goto fail;
        }

        memset(usage, 0, k * sizeof(*usage));
        memset(first_gamma, 0, k * sizeof(*first_gamma));
        memset(transition_sum, 0, k * k * sizeof(*transition_sum));
        memset(transition_den, 0, k * sizeof(*transition_den));
        memset(weighted_sum, 0, k * PARAM_CHANNELS * sizeof(*weighted_sum));
        memset(weighted_square, 0, k * PARAM_CHANNELS * sizeof(*weighted_square));
        memset(final_dispersion_fallback, 0,
               k * PARAM_CHANNELS * sizeof(*final_dispersion_fallback));

        for (size_t s = 0; s < observations->n_sequences; s++) {
            const ObservationSequence *sequence = &observations->sequences[s];
            for (size_t t = 0; t < sequence->length; t++) {
                for (int state = 0; state < params->K; state++) {
                    double gamma = exp(posterior.loggamma[s][t * k + (size_t)state]);
                    if (!isfinite(gamma) || gamma < 0.0) gamma = 0.0;
                    usage[state] += gamma;
                    if (t == 0) first_gamma[state] += gamma;
                    for (int c = 0; c < PARAM_CHANNELS; c++) {
                        size_t index = (size_t)state * PARAM_CHANNELS + (size_t)c;
                        double count = (double)sequence->rows[t].counts[c];
                        weighted_sum[index] += gamma * count;
                        weighted_square[index] += gamma * count * count;
                    }
                }
            }
            for (size_t t = 0; t + 1 < sequence->length; t++) {
                for (int state = 0; state < params->K; state++) {
                    double denominator = exp(
                        posterior.loggamma[s][t * k + (size_t)state]);
                    if (!isfinite(denominator) || denominator < 0.0) denominator = 0.0;
                    transition_den[state] += denominator;
                    for (int next = 0; next < params->K; next++) {
                        size_t pair = (size_t)state * k + (size_t)next;
                        double xi = exp(posterior.logxi[s][t * k * k + pair]);
                        if (!isfinite(xi) || xi < 0.0) xi = 0.0;
                        transition_sum[pair] += xi;
                    }
                }
            }
        }

        memcpy(old_pi, params->pi, k * sizeof(*old_pi));
        memcpy(old_transition, params->transition, k * k * sizeof(*old_transition));
        memcpy(old_mean, params->mean, k * PARAM_CHANNELS * sizeof(*old_mean));
        memcpy(old_dispersion, params->dispersion,
               k * PARAM_CHANNELS * sizeof(*old_dispersion));

        for (int state = 0; state < params->K; state++) {
            params->pi[state] = first_gamma[state] /
                                (double)observations->n_sequences;
        }
        normalize_probabilities(params->pi, params->K);

        size_t collapsed_this_iteration = 0;
        for (int state = 0; state < params->K; state++) {
            if (!isfinite(usage[state]) || usage[state] <= MIN_USAGE) {
                collapsed_this_iteration++;
                for (int c = 0; c < PARAM_CHANNELS; c++) {
                    size_t index = (size_t)state * PARAM_CHANNELS + (size_t)c;
                    params->mean[index] = old_mean[index];
                    params->dispersion[index] = old_dispersion[index];
                }
            } else {
                for (int c = 0; c < PARAM_CHANNELS; c++) {
                    size_t index = (size_t)state * PARAM_CHANNELS + (size_t)c;
                    double mean = weighted_sum[index] / usage[state];
                    double second = weighted_square[index] / usage[state];
                    if (!isfinite(mean) || mean < MIN_MEAN) mean = MIN_MEAN;
                    params->mean[index] = mean;
                    double variance = second - mean * mean;
                    if (!isfinite(variance) || variance < 0.0) variance = 0.0;
                    if (variance > mean + DBL_EPSILON && isfinite(variance)) {
                        double dispersion = mean * mean / (variance - mean);
                        params->dispersion[index] =
                            isfinite(dispersion) && dispersion > 0.0
                                ? dispersion : old_dispersion[index];
                    } else {
                        final_dispersion_fallback[index] = 1;
                        params->dispersion[index] = old_dispersion[index];
                    }
                    if (!isfinite(params->dispersion[index]) ||
                        params->dispersion[index] <= 0.0) {
                        params->dispersion[index] = 1.0;
                    }
                }
            }

            double *row = &params->transition[(size_t)state * k];
            if (transition_den[state] <= MIN_USAGE ||
                !isfinite(transition_den[state])) {
                memcpy(row, &old_transition[(size_t)state * k],
                       k * sizeof(*row));
            } else {
                for (int next = 0; next < params->K; next++) {
                    row[next] = transition_sum[(size_t)state * k + (size_t)next] /
                                transition_den[state];
                }
            }
            normalize_probabilities(row, params->K);
        }
        computed.collapsed_state_events += collapsed_this_iteration;

        HMMResult next = {0};
        int forward_ok = hmm_forward(observations, params, &next);
        double next_loglik = forward_ok == 0 ? total_loglik(&next) : -INFINITY;
        free_hmm_backward_result(&backward);
        free_hmm_posterior_result(&posterior);
        if (forward_ok != 0 || !isfinite(next_loglik)) {
            restore_params(params, old_pi, old_transition, old_mean, old_dispersion);
            free_hmm_result(&next);
            free_hmm_result(&current);
            fprintf(stderr, "ERROR: Baum-Welch produced a non-finite likelihood\n");
            goto fail;
        }

        computed.loglik_history[iteration] = next_loglik;
        computed.history_length = (size_t)iteration + 1;
        computed.iterations = (size_t)iteration;
        double previous = computed.loglik_history[iteration - 1];
        double delta = next_loglik - previous;
        fprintf(stderr,
                "Baum-Welch iteration %d/%d: total_log_likelihood=%.17g "
                "delta=%.17g collapsed_states=%zu\n",
                iteration, max_iterations, next_loglik, delta, collapsed_this_iteration);
        if (collapsed_this_iteration != 0) {
            for (int state = 0; state < params->K; state++) {
                if (usage[state] <= MIN_USAGE) {
                    fprintf(stderr, "  collapsed state %d usage=%.17g\n",
                            state, usage[state]);
                }
            }
        }

        if (delta < 0.0) {
            computed.likelihood_decreases++;
            restore_params(params, old_pi, old_transition, old_mean, old_dispersion);
            free_hmm_result(&next);
            computed.stop_reason = HMM_BW_STOP_LIKELIHOOD_DECREASE;
            break;
        }
        free_hmm_result(&current);
        current = next;
        if (delta < tolerance) {
            computed.stop_reason = HMM_BW_CONVERGED_IMPROVEMENT;
            break;
        }
        if (iteration == max_iterations) {
            computed.stop_reason = HMM_BW_STOP_MAX_ITERATIONS;
        }
    }

    free_hmm_result(&current);
    free(old_pi);
    free(old_transition);
    free(old_mean);
    free(old_dispersion);
    free(usage);
    free(first_gamma);
    free(transition_sum);
    free(transition_den);
    free(weighted_sum);
    free(weighted_square);
    fprintf(stderr, "Final-iteration NB dispersion fallbacks (variance <= mean):\n");
    int any_dispersion_fallback = 0;
    for (int state = 0; state < params->K; state++) {
        for (int channel = 0; channel < PARAM_CHANNELS; channel++) {
            size_t index = (size_t)state * PARAM_CHANNELS + (size_t)channel;
            if (final_dispersion_fallback[index]) {
                fprintf(stderr, "  state=%d channel=%s\n",
                        state, CHANNEL_NAMES[channel]);
                any_dispersion_fallback = 1;
            }
        }
    }
    if (!any_dispersion_fallback) fprintf(stderr, "  none\n");
    free(final_dispersion_fallback);
    clock_gettime(CLOCK_MONOTONIC, &finished);
    computed.elapsed_seconds = elapsed_seconds(&started, &finished);
    if (computed.history_length == 0) computed.history_length = computed.iterations + 1;
    fprintf(stderr,
            "Baum-Welch complete: iterations=%zu elapsed=%.3fs "
            "collapsed_state_events=%zu likelihood_decreases=%zu reason=%s\n",
            computed.iterations, computed.elapsed_seconds,
            computed.collapsed_state_events, computed.likelihood_decreases,
            hmm_baumwelch_stop_reason_name(computed.stop_reason));
    free_hmm_baumwelch_result(result);
    *result = computed;
    return 0;

fail:
    free(old_pi);
    free(old_transition);
    free(old_mean);
    free(old_dispersion);
    free(usage);
    free(first_gamma);
    free(transition_sum);
    free(transition_den);
    free(weighted_sum);
    free(weighted_square);
    free(final_dispersion_fallback);
    free_hmm_baumwelch_result(&computed);
    return -1;
}
