#ifndef HMM_POSTERIOR_H
#define HMM_POSTERIOR_H

#include <stddef.h>
#include "hmm_backward.h"
#include "hmm_forward.h"

typedef struct {
    size_t n_sequences;
    int K;
    double **loggamma; /* One K * sequence_length allocation per sequence. */
    double **logxi;    /* One K * K * (sequence_length - 1) allocation per sequence. */
} HMMPosteriorResult;

int hmm_posterior(const ObservationData *observations,
                  const HMMParams *params,
                  const HMMResult *forward,
                  const HMMBackwardResult *backward,
                  HMMPosteriorResult *result);
void free_hmm_posterior_result(HMMPosteriorResult *result);

#endif
