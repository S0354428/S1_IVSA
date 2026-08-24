#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include "hmm_baumwelch.h"
#include "hmm_backward.h"
#include "hmm_forward.h"
#include "hmm_posterior.h"
#include "hmm_viterbi.h"
#include "obs_io.h"
#include "params_io.h"

static void usage(const char *program)
{
    fprintf(stderr,
            "Usage: %s <observations.csv> <output_prefix> [-k K] [-p params.csv] "
            "[--posteriors] [--viterbi] [--train] [--max-iters N] [--tol DELTA] "
            "[--restarts N] [--seed N]\n",
            program);
}

static int parse_positive_int(const char *text, int *value)
{
    char *end;
    errno = 0;
    long parsed = strtol(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' ||
        parsed < 1 || parsed > INT_MAX) return -1;
    *value = (int)parsed;
    return 0;
}

static int parse_nonnegative_double(const char *text, double *value)
{
    char *end;
    errno = 0;
    double parsed = strtod(text, &end);
    if (errno != 0 || end == text || *end != '\0' ||
        !isfinite(parsed) || parsed < 0.0) return -1;
    *value = parsed;
    return 0;
}

static int parse_seed(const char *text, unsigned long long *value)
{
    char *end;
    errno = 0;
    unsigned long long parsed = strtoull(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0') return -1;
    *value = parsed;
    return 0;
}

static unsigned long long next_random(unsigned long long *state)
{
    unsigned long long value = *state;
    value ^= value << 13;
    value ^= value >> 7;
    value ^= value << 17;
    *state = value;
    return value;
}

static double random_unit(unsigned long long *state)
{
    return (double)(next_random(state) >> 11) / 9007199254740992.0;
}

static void normalize_probabilities(double *values, int n)
{
    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += values[i];
    for (int i = 0; i < n; i++) values[i] /= sum;
}

static int clone_params(const HMMParams *source, HMMParams *destination)
{
    if (hmm_params_alloc(destination, source->K) != 0) return -1;
    size_t k = (size_t)source->K;
    memcpy(destination->pi, source->pi, k * sizeof(*source->pi));
    memcpy(destination->transition, source->transition,
           k * k * sizeof(*source->transition));
    memcpy(destination->mean, source->mean,
           k * PARAM_CHANNELS * sizeof(*source->mean));
    memcpy(destination->dispersion, source->dispersion,
           k * PARAM_CHANNELS * sizeof(*source->dispersion));
    return 0;
}

static int generate_restart_params(const ObservationData *observations, int k,
                                   unsigned long long seed, HMMParams *params)
{
    if (hmm_params_alloc(params, k) != 0) return -1;
    unsigned long long random_state = seed == 0 ? 0x9e3779b97f4a7c15ULL : seed;
    double channel_min[PARAM_CHANNELS];
    double channel_max[PARAM_CHANNELS];
    for (int c = 0; c < PARAM_CHANNELS; c++) {
        channel_min[c] = HUGE_VAL;
        channel_max[c] = -HUGE_VAL;
    }
    for (size_t s = 0; s < observations->n_sequences; s++) {
        for (size_t t = 0; t < observations->sequences[s].length; t++) {
            for (int c = 0; c < PARAM_CHANNELS; c++) {
                double count = observations->sequences[s].rows[t].counts[c];
                if (count < channel_min[c]) channel_min[c] = count;
                if (count > channel_max[c]) channel_max[c] = count;
            }
        }
    }
    for (int i = 0; i < k; i++) {
        params->pi[i] = random_unit(&random_state) + 1e-6;
        for (int j = 0; j < k; j++) {
            params->transition[(size_t)i * k + j] =
                random_unit(&random_state) + 1e-6;
        }
        for (int c = 0; c < PARAM_CHANNELS; c++) {
            double range = channel_max[c] - channel_min[c];
            double lower = channel_min[c];
            double upper = channel_max[c];
            if (!isfinite(range) || range <= 0.0) {
                lower = 0.0;
                upper = fmax(1.0, channel_max[c] + 1.0);
                range = upper - lower;
            }
            /* Ordered bands keep random starts data-directed without making
             * the state labels part of the EM math. */
            double band = ((double)i + 0.5) / (double)k;
            double jitter = (random_unit(&random_state) - 0.5) / (double)k;
            double mean = lower + fmin(1.0, fmax(0.0, band + jitter)) * range;
            params->mean[(size_t)i * PARAM_CHANNELS + c] = fmax(1e-6, mean);
            params->dispersion[(size_t)i * PARAM_CHANNELS + c] = 2.0;
        }
    }
    normalize_probabilities(params->pi, k);
    for (int i = 0; i < k; i++) {
        normalize_probabilities(&params->transition[(size_t)i * k], k);
    }
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 3) {
        usage(argv[0]);
        return EXIT_FAILURE;
    }

    const char *observations_path = argv[1];
    const char *output_prefix = argv[2];
    const char *params_path = NULL;
    int requested_k = 3;
    int have_k = 0;
    int write_posteriors = 0;
    int write_viterbi = 0;
    int train = 0;
    int max_iterations = 100;
    double tolerance = 0.001;
    int restarts = 1;
    unsigned long long base_seed = 1;

    for (int i = 3; i < argc; i++) {
        if (strcmp(argv[i], "-k") == 0) {
            if (++i >= argc || parse_positive_int(argv[i], &requested_k) != 0) {
                fprintf(stderr, "ERROR: -k requires a positive integer K\n");
                usage(argv[0]);
                return EXIT_FAILURE;
            }
            have_k = 1;
        } else if (strcmp(argv[i], "-p") == 0) {
            if (++i >= argc || argv[i][0] == '\0') {
                fprintf(stderr, "ERROR: -p requires a parameter CSV path\n");
                usage(argv[0]);
                return EXIT_FAILURE;
            }
            params_path = argv[i];
        } else if (strcmp(argv[i], "--posteriors") == 0) {
            write_posteriors = 1;
        } else if (strcmp(argv[i], "--viterbi") == 0) {
            write_viterbi = 1;
        } else if (strcmp(argv[i], "--train") == 0) {
            train = 1;
        } else if (strcmp(argv[i], "--max-iters") == 0) {
            if (++i >= argc || parse_positive_int(argv[i], &max_iterations) != 0) {
                fprintf(stderr, "ERROR: --max-iters requires a positive integer\n");
                usage(argv[0]);
                return EXIT_FAILURE;
            }
        } else if (strcmp(argv[i], "--tol") == 0) {
            if (++i >= argc || parse_nonnegative_double(argv[i], &tolerance) != 0) {
                fprintf(stderr, "ERROR: --tol requires a non-negative number\n");
                usage(argv[0]);
                return EXIT_FAILURE;
            }
        } else if (strcmp(argv[i], "--restarts") == 0) {
            if (++i >= argc || parse_positive_int(argv[i], &restarts) != 0) {
                fprintf(stderr, "ERROR: --restarts requires a positive integer\n");
                usage(argv[0]);
                return EXIT_FAILURE;
            }
        } else if (strcmp(argv[i], "--seed") == 0) {
            if (++i >= argc || parse_seed(argv[i], &base_seed) != 0) {
                fprintf(stderr, "ERROR: --seed requires a non-negative integer\n");
                usage(argv[0]);
                return EXIT_FAILURE;
            }
        } else {
            fprintf(stderr, "ERROR: unknown option '%s'\n", argv[i]);
            usage(argv[0]);
            return EXIT_FAILURE;
        }
    }

    ObservationData observations = {0};
    HMMParams params = {0};
    HMMResult result = {0};
    HMMBackwardResult backward = {0};
    HMMPosteriorResult posterior = {0};
    HMMViterbiResult viterbi = {0};
    HMMBaumWelchResult baumwelch = {0};
    char *init_path = NULL;
    char *loglik_path = NULL;
    char *logalpha_path = NULL;
    char *logbeta_path = NULL;
    char *gamma_path = NULL;
    char *xi_path = NULL;
    char *viterbi_path = NULL;
    char *viterbi_loglik_path = NULL;
    char *bw_loglik_path = NULL;
    char *bw_params_path = NULL;
    char *bw_restarts_path = NULL;
    int status = EXIT_FAILURE;

    if (load_observations_csv(observations_path, &observations) != 0) goto cleanup;

    if (params_path != NULL) {
        if (load_params_csv(params_path, &params) != 0) goto cleanup;
        if (have_k && requested_k != params.K) {
            fprintf(stderr, "ERROR: -k %d does not match parameter file K=%d\n",
                    requested_k, params.K);
            goto cleanup;
        }
    } else {
        if (generate_default_params(requested_k, &params) != 0) {
            fprintf(stderr, "ERROR: could not allocate default parameters\n");
            goto cleanup;
        }
        size_t length = strlen(output_prefix) + strlen("_init_params.csv") + 1;
        init_path = malloc(length);
        if (init_path == NULL) {
            fprintf(stderr, "ERROR: out of memory building output path\n");
            goto cleanup;
        }
        snprintf(init_path, length, "%s_init_params.csv", output_prefix);
        if (save_params_csv(init_path, &params) != 0) goto cleanup;
    }

    if (restarts > 1 && !train) {
        fprintf(stderr, "ERROR: --restarts requires --train\n");
        goto cleanup;
    }
    if (train && restarts == 1) {
        if (hmm_baumwelch_train(&observations, &params, max_iterations,
                                tolerance, &baumwelch) != 0) goto cleanup;
    } else if (train) {
        typedef struct {
            unsigned long long seed;
            double loglik;
            size_t iterations;
            int success;
        } RestartSummary;
        if ((size_t)restarts > SIZE_MAX / sizeof(RestartSummary)) {
            fprintf(stderr, "ERROR: too many Baum-Welch restarts\n");
            goto cleanup;
        }
        RestartSummary *summaries = calloc((size_t)restarts, sizeof(*summaries));
        if (summaries == NULL) {
            fprintf(stderr, "ERROR: out of memory allocating restart summaries\n");
            goto cleanup;
        }
        HMMParams winner = {0};
        HMMBaumWelchResult winner_result = {0};
        double winner_loglik = -INFINITY;
        int winner_index = -1;
        struct timespec restart_started, restart_finished;
        clock_gettime(CLOCK_MONOTONIC, &restart_started);
        for (int restart = 0; restart < restarts; restart++) {
            unsigned long long seed = base_seed + (unsigned long long)restart;
            HMMParams candidate = {0};
            HMMBaumWelchResult candidate_result = {0};
            int initialized = restart == 0
                ? clone_params(&params, &candidate) == 0
                : generate_restart_params(&observations, params.K, seed, &candidate) == 0;
            summaries[restart].seed = seed;
            summaries[restart].loglik = -INFINITY;
            if (!initialized ||
                hmm_baumwelch_train(&observations, &candidate, max_iterations,
                                    tolerance, &candidate_result) != 0) {
                fprintf(stderr, "Baum-Welch restart %d failed (seed=%llu)\n",
                        restart + 1, seed);
                free_hmm_baumwelch_result(&candidate_result);
                free_hmm_params(&candidate);
                continue;
            }
            size_t last = candidate_result.history_length == 0
                ? 0 : candidate_result.history_length - 1;
            double loglik = candidate_result.loglik_history[last];
            summaries[restart].loglik = loglik;
            summaries[restart].iterations = candidate_result.iterations;
            summaries[restart].success = isfinite(loglik);
            fprintf(stderr, "Baum-Welch restart %d: seed=%llu final_loglik=%.17g "
                            "iterations=%zu\n", restart + 1, seed, loglik,
                            candidate_result.iterations);
            if (summaries[restart].success && loglik > winner_loglik) {
                free_hmm_params(&winner);
                if (clone_params(&candidate, &winner) != 0) {
                    free_hmm_baumwelch_result(&candidate_result);
                    free_hmm_params(&candidate);
                    free(summaries);
                    free_hmm_baumwelch_result(&winner_result);
                    free_hmm_params(&winner);
                    goto cleanup;
                }
                winner_loglik = loglik;
                winner_index = restart;
                free_hmm_baumwelch_result(&winner_result);
                winner_result.loglik_history =
                    malloc(candidate_result.history_length *
                           sizeof(*winner_result.loglik_history));
                if (winner_result.loglik_history == NULL) {
                    free_hmm_baumwelch_result(&candidate_result);
                    free_hmm_params(&candidate);
                    free(summaries);
                    free_hmm_params(&winner);
                    free_hmm_baumwelch_result(&winner_result);
                    goto cleanup;
                }
                memcpy(winner_result.loglik_history,
                       candidate_result.loglik_history,
                       candidate_result.history_length *
                       sizeof(*winner_result.loglik_history));
                winner_result.history_length = candidate_result.history_length;
                winner_result.iterations = candidate_result.iterations;
                winner_result.stop_reason = candidate_result.stop_reason;
                winner_result.collapsed_state_events =
                    candidate_result.collapsed_state_events;
                winner_result.likelihood_decreases =
                    candidate_result.likelihood_decreases;
                winner_result.elapsed_seconds = candidate_result.elapsed_seconds;
            }
            free_hmm_baumwelch_result(&candidate_result);
            free_hmm_params(&candidate);
        }
        clock_gettime(CLOCK_MONOTONIC, &restart_finished);
        if (winner_index < 0) {
            fprintf(stderr, "ERROR: no Baum-Welch restart completed successfully\n");
            free(summaries);
            free_hmm_params(&winner);
            goto cleanup;
        }
        free_hmm_params(&params);
        params = winner;
        baumwelch = winner_result;
        fprintf(stderr, "Baum-Welch restarts complete: count=%d winner=%d "
                        "loglik=%.17g elapsed=%.3fs\n", restarts, winner_index + 1,
                        winner_loglik,
                        (double)(restart_finished.tv_sec - restart_started.tv_sec) +
                        (double)(restart_finished.tv_nsec - restart_started.tv_nsec) / 1e9);
        size_t length = strlen(output_prefix) + strlen("_bw_restarts_summary.csv") + 1;
        bw_restarts_path = malloc(length);
        if (bw_restarts_path == NULL) {
            free(summaries);
            goto cleanup;
        }
        snprintf(bw_restarts_path, length, "%s_bw_restarts_summary.csv", output_prefix);
        FILE *summary_file = fopen(bw_restarts_path, "w");
        if (summary_file == NULL) {
            fprintf(stderr, "ERROR: cannot write '%s'\n", bw_restarts_path);
            free(summaries);
            goto cleanup;
        }
        fprintf(summary_file, "restart_index,seed,final_log_likelihood,num_iterations,is_winner\n");
        for (int restart = 0; restart < restarts; restart++) {
            fprintf(summary_file, "%d,%llu,%.17g,%zu,%s\n", restart + 1,
                    summaries[restart].seed, summaries[restart].loglik,
                    summaries[restart].iterations,
                    restart == winner_index ? "true" : "false");
        }
        if (fclose(summary_file) != 0) {
            free(summaries);
            goto cleanup;
        }
        free(summaries);
    }
    if (hmm_forward(&observations, &params, &result) != 0) goto cleanup;
    if (write_viterbi) {
        if (hmm_viterbi(&observations, &params, &viterbi) != 0) goto cleanup;

        const double tolerance = 1e-9;
        int likelihood_violation = 0;
        for (size_t s = 0; s < observations.n_sequences; s++) {
            double best_path_log_prob = viterbi.best_path_log_prob[s];
            double forward_loglik = result.loglik[s];
            if (!isfinite(best_path_log_prob) || !isfinite(forward_loglik) ||
                best_path_log_prob > forward_loglik + tolerance) {
                fprintf(stderr,
                        "ERROR: Viterbi/forward likelihood violation for sequence %d: "
                        "best_path_log_prob=%.17g, forward_loglik=%.17g, tolerance=%.3g\n",
                        observations.sequences[s].sequence_id,
                        best_path_log_prob, forward_loglik, tolerance);
                likelihood_violation = 1;
            }
        }
        if (likelihood_violation) goto cleanup;
    }
    if (write_posteriors) {
        if (hmm_backward(&observations, &params, &backward) != 0 ||
            hmm_posterior(&observations, &params, &result, &backward, &posterior) != 0) {
            goto cleanup;
        }
    }

    {
        size_t length = strlen(output_prefix) + strlen("_loglik.csv") + 1;
        loglik_path = malloc(length);
        if (loglik_path == NULL) {
            fprintf(stderr, "ERROR: out of memory building output path\n");
            goto cleanup;
        }
        snprintf(loglik_path, length, "%s_loglik.csv", output_prefix);
    }
    {
        size_t length = strlen(output_prefix) + strlen("_logalpha.csv") + 1;
        logalpha_path = malloc(length);
        if (logalpha_path == NULL) {
            fprintf(stderr, "ERROR: out of memory building output path\n");
            goto cleanup;
        }
        snprintf(logalpha_path, length, "%s_logalpha.csv", output_prefix);
    }
    if (write_posteriors) {
        size_t length = strlen(output_prefix) + strlen("_logbeta.csv") + 1;
        logbeta_path = malloc(length);
        if (logbeta_path == NULL) {
            fprintf(stderr, "ERROR: out of memory building output path\n");
            goto cleanup;
        }
        snprintf(logbeta_path, length, "%s_logbeta.csv", output_prefix);

        length = strlen(output_prefix) + strlen("_gamma.csv") + 1;
        gamma_path = malloc(length);
        if (gamma_path == NULL) {
            fprintf(stderr, "ERROR: out of memory building output path\n");
            goto cleanup;
        }
        snprintf(gamma_path, length, "%s_gamma.csv", output_prefix);

        length = strlen(output_prefix) + strlen("_xi.csv") + 1;
        xi_path = malloc(length);
        if (xi_path == NULL) {
            fprintf(stderr, "ERROR: out of memory building output path\n");
            goto cleanup;
        }
        snprintf(xi_path, length, "%s_xi.csv", output_prefix);
    }
    if (write_viterbi) {
        size_t length = strlen(output_prefix) + strlen("_viterbi.csv") + 1;
        viterbi_path = malloc(length);
        if (viterbi_path == NULL) {
            fprintf(stderr, "ERROR: out of memory building output path\n");
            goto cleanup;
        }
        snprintf(viterbi_path, length, "%s_viterbi.csv", output_prefix);

        length = strlen(output_prefix) + strlen("_viterbi_loglik.csv") + 1;
        viterbi_loglik_path = malloc(length);
        if (viterbi_loglik_path == NULL) {
            fprintf(stderr, "ERROR: out of memory building output path\n");
            goto cleanup;
        }
        snprintf(viterbi_loglik_path, length, "%s_viterbi_loglik.csv", output_prefix);
    }
    if (train) {
        size_t length = strlen(output_prefix) + strlen("_bw_loglik_history.csv") + 1;
        bw_loglik_path = malloc(length);
        if (bw_loglik_path == NULL) {
            fprintf(stderr, "ERROR: out of memory building output path\n");
            goto cleanup;
        }
        snprintf(bw_loglik_path, length, "%s_bw_loglik_history.csv", output_prefix);

        length = strlen(output_prefix) + strlen("_bw_final_params.csv") + 1;
        bw_params_path = malloc(length);
        if (bw_params_path == NULL) {
            fprintf(stderr, "ERROR: out of memory building output path\n");
            goto cleanup;
        }
        snprintf(bw_params_path, length, "%s_bw_final_params.csv", output_prefix);
        if (restarts == 1) {
            /* No restart summary is needed for the historical single-run mode. */
        }
    }

    if (train) {
        FILE *history = fopen(bw_loglik_path, "w");
        if (history == NULL) {
            fprintf(stderr, "ERROR: cannot write '%s'\n", bw_loglik_path);
            goto cleanup;
        }
        fprintf(history, "iteration,total_log_likelihood\n");
        for (size_t i = 0; i < baumwelch.history_length; i++) {
            fprintf(history, "%zu,%.17g\n", i, baumwelch.loglik_history[i]);
        }
        if (fclose(history) != 0 || save_params_csv(bw_params_path, &params) != 0) {
            fprintf(stderr, "ERROR: failed writing Baum-Welch outputs\n");
            goto cleanup;
        }
    }

    FILE *loglik = fopen(loglik_path, "w");
    if (loglik == NULL) {
        fprintf(stderr, "ERROR: cannot write '%s'\n", loglik_path);
        goto cleanup;
    }
    fprintf(loglik, "sequence_id,sequence_length,log_likelihood\n");
    for (size_t s = 0; s < observations.n_sequences; s++) {
        fprintf(loglik, "%d,%zu,%.17g\n",
                observations.sequences[s].sequence_id,
                observations.sequences[s].length, result.loglik[s]);
    }
    if (fclose(loglik) != 0) {
        fprintf(stderr, "ERROR: failed writing '%s'\n", loglik_path);
        goto cleanup;
    }

    FILE *logalpha = fopen(logalpha_path, "w");
    if (logalpha == NULL) {
        fprintf(stderr, "ERROR: cannot write '%s'\n", logalpha_path);
        goto cleanup;
    }
    fprintf(logalpha, "sequence_id,step_index,state,log_alpha\n");
    for (size_t s = 0; s < observations.n_sequences; s++) {
        const ObservationSequence *sequence = &observations.sequences[s];
        for (size_t t = 0; t < sequence->length; t++) {
            for (int state = 0; state < params.K; state++) {
                fprintf(logalpha, "%d,%d,%d,%.17g\n",
                        sequence->sequence_id, sequence->rows[t].step_index,
                        state, result.logalpha[s][t * (size_t)params.K + state]);
            }
        }
    }
    if (fclose(logalpha) != 0) {
        fprintf(stderr, "ERROR: failed writing '%s'\n", logalpha_path);
        goto cleanup;
    }

    if (write_posteriors) {
        FILE *logbeta = fopen(logbeta_path, "w");
        if (logbeta == NULL) {
            fprintf(stderr, "ERROR: cannot write '%s'\n", logbeta_path);
            goto cleanup;
        }
        fprintf(logbeta, "sequence_id,step_index,state,log_beta\n");
        for (size_t s = 0; s < observations.n_sequences; s++) {
            const ObservationSequence *sequence = &observations.sequences[s];
            for (size_t t = 0; t < sequence->length; t++) {
                for (int state = 0; state < params.K; state++) {
                    double value = backward.logbeta[s][t * (size_t)params.K + state];
                    if (!isfinite(value)) {
                        fprintf(stderr,
                                "ERROR: non-finite log-beta for sequence %d step %d state %d\n",
                                sequence->sequence_id, sequence->rows[t].step_index, state);
                        fclose(logbeta);
                        goto cleanup;
                    }
                    fprintf(logbeta, "%d,%d,%d,%.17g\n",
                            sequence->sequence_id, sequence->rows[t].step_index,
                            state, value);
                }
            }
        }
        if (fclose(logbeta) != 0) {
            fprintf(stderr, "ERROR: failed writing '%s'\n", logbeta_path);
            goto cleanup;
        }

        FILE *gamma = fopen(gamma_path, "w");
        if (gamma == NULL) {
            fprintf(stderr, "ERROR: cannot write '%s'\n", gamma_path);
            goto cleanup;
        }
        fprintf(gamma, "sequence_id,step_index,state,gamma\n");
        for (size_t s = 0; s < observations.n_sequences; s++) {
            const ObservationSequence *sequence = &observations.sequences[s];
            for (size_t t = 0; t < sequence->length; t++) {
                for (int state = 0; state < params.K; state++) {
                    double probability =
                        exp(posterior.loggamma[s][t * (size_t)params.K + state]);
                    if (!isfinite(probability)) {
                        fprintf(stderr,
                                "ERROR: non-finite gamma for sequence %d step %d state %d\n",
                                sequence->sequence_id, sequence->rows[t].step_index, state);
                        fclose(gamma);
                        goto cleanup;
                    }
                    fprintf(gamma, "%d,%d,%d,%.17g\n",
                            sequence->sequence_id, sequence->rows[t].step_index,
                            state, probability);
                }
            }
        }
        if (fclose(gamma) != 0) {
            fprintf(stderr, "ERROR: failed writing '%s'\n", gamma_path);
            goto cleanup;
        }

        FILE *xi = fopen(xi_path, "w");
        if (xi == NULL) {
            fprintf(stderr, "ERROR: cannot write '%s'\n", xi_path);
            goto cleanup;
        }
        fprintf(xi, "sequence_id,step_index,state_i,state_j,xi\n");
        for (size_t s = 0; s < observations.n_sequences; s++) {
            const ObservationSequence *sequence = &observations.sequences[s];
            size_t pair_count = (size_t)params.K * (size_t)params.K;
            for (size_t t = 0; t + 1 < sequence->length; t++) {
                for (int state = 0; state < params.K; state++) {
                    for (int next = 0; next < params.K; next++) {
                        size_t pair = (size_t)state * (size_t)params.K + (size_t)next;
                        double probability = exp(
                            posterior.logxi[s][t * pair_count + pair]);
                        if (!isfinite(probability)) {
                            fprintf(stderr,
                                    "ERROR: non-finite xi for sequence %d step %d "
                                    "states %d,%d\n",
                                    sequence->sequence_id, sequence->rows[t].step_index,
                                    state, next);
                            fclose(xi);
                            goto cleanup;
                        }
                        fprintf(xi, "%d,%d,%d,%d,%.17g\n",
                                sequence->sequence_id, sequence->rows[t].step_index,
                                state, next, probability);
                    }
                }
            }
        }
        if (fclose(xi) != 0) {
            fprintf(stderr, "ERROR: failed writing '%s'\n", xi_path);
            goto cleanup;
        }
    }

    if (write_viterbi) {
        FILE *viterbi_file = fopen(viterbi_path, "w");
        if (viterbi_file == NULL) {
            fprintf(stderr, "ERROR: cannot write '%s'\n", viterbi_path);
            goto cleanup;
        }
        fprintf(viterbi_file, "sequence_id,step_index,state\n");
        for (size_t s = 0; s < observations.n_sequences; s++) {
            const ObservationSequence *sequence = &observations.sequences[s];
            for (size_t t = 0; t < sequence->length; t++) {
                int state = viterbi.path[s][t];
                if (state < 0 || state >= params.K) {
                    fprintf(stderr,
                            "ERROR: invalid Viterbi state for sequence %d step %d\n",
                            sequence->sequence_id, sequence->rows[t].step_index);
                    fclose(viterbi_file);
                    goto cleanup;
                }
                fprintf(viterbi_file, "%d,%d,%d\n",
                        sequence->sequence_id, sequence->rows[t].step_index, state);
            }
        }
        if (fclose(viterbi_file) != 0) {
            fprintf(stderr, "ERROR: failed writing '%s'\n", viterbi_path);
            goto cleanup;
        }

        FILE *viterbi_loglik = fopen(viterbi_loglik_path, "w");
        if (viterbi_loglik == NULL) {
            fprintf(stderr, "ERROR: cannot write '%s'\n", viterbi_loglik_path);
            goto cleanup;
        }
        fprintf(viterbi_loglik, "sequence_id,best_path_log_prob\n");
        for (size_t s = 0; s < observations.n_sequences; s++) {
            double value = viterbi.best_path_log_prob[s];
            if (!isfinite(value)) {
                fprintf(stderr,
                        "ERROR: non-finite Viterbi log probability for sequence %d\n",
                        observations.sequences[s].sequence_id);
                fclose(viterbi_loglik);
                goto cleanup;
            }
            fprintf(viterbi_loglik, "%d,%.17g\n",
                    observations.sequences[s].sequence_id, value);
        }
        if (fclose(viterbi_loglik) != 0) {
            fprintf(stderr, "ERROR: failed writing '%s'\n", viterbi_loglik_path);
            goto cleanup;
        }
    }

    status = EXIT_SUCCESS;

cleanup:
    free(init_path);
    free(loglik_path);
    free(logalpha_path);
    free(logbeta_path);
    free(gamma_path);
    free(xi_path);
    free(viterbi_path);
    free(viterbi_loglik_path);
    free(bw_loglik_path);
    free(bw_params_path);
    free_hmm_baumwelch_result(&baumwelch);
    free_hmm_posterior_result(&posterior);
    free_hmm_backward_result(&backward);
    free_hmm_viterbi_result(&viterbi);
    free_hmm_result(&result);
    free_hmm_params(&params);
    free_observations(&observations);
    return status;
}
