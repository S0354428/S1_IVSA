#ifndef HMM_BACKWARD_H
#define HMM_BACKWARD_H

#include <stddef.h>
#include "obs_io.h"
#include "params_io.h"

typedef struct {
    size_t n_sequences;
    double **logbeta; /* One K * sequence_length allocation per sequence. */
} HMMBackwardResult;

int hmm_backward(const ObservationData *observations,
                 const HMMParams *params,
                 HMMBackwardResult *result);
void free_hmm_backward_result(HMMBackwardResult *result);

#endif
