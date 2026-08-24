#ifndef HMM_BAUMWELCH_H
#define HMM_BAUMWELCH_H

#include <stddef.h>
#include "obs_io.h"
#include "params_io.h"

typedef enum {
    HMM_BW_CONVERGED_IMPROVEMENT = 0,
    HMM_BW_STOP_LIKELIHOOD_DECREASE,
    HMM_BW_STOP_MAX_ITERATIONS
} HMMBaumWelchStopReason;

typedef struct {
    double *loglik_history;
    size_t history_length;
    size_t iterations;
    size_t collapsed_state_events;
    size_t likelihood_decreases;
    HMMBaumWelchStopReason stop_reason;
    double elapsed_seconds;
} HMMBaumWelchResult;

int hmm_baumwelch_train(const ObservationData *observations,
                        HMMParams *params,
                        int max_iterations,
                        double tolerance,
                        HMMBaumWelchResult *result);
void free_hmm_baumwelch_result(HMMBaumWelchResult *result);
const char *hmm_baumwelch_stop_reason_name(HMMBaumWelchStopReason reason);

#endif
