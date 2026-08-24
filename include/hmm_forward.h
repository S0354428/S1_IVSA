#ifndef HMM_FORWARD_H
#define HMM_FORWARD_H

#include <stddef.h>
#include "obs_io.h"
#include "params_io.h"

typedef struct {
    size_t n_sequences;
    double **logalpha; /* One K * sequence_length allocation per sequence. */
    double *loglik;
} HMMResult;

int hmm_forward(const ObservationData *observations,
                const HMMParams *params,
                HMMResult *result);
double hmm_log_emission(const Observation *observation,
                        const HMMParams *params,
                        int state);
void free_hmm_result(HMMResult *result);

#endif
