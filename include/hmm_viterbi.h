#ifndef HMM_VITERBI_H
#define HMM_VITERBI_H

#include <stddef.h>
#include "obs_io.h"
#include "params_io.h"

typedef struct {
    size_t n_sequences;
    int K;
    int **path;                 /* One state index per observation row. */
    double *best_path_log_prob; /* One maximum joint log probability per sequence. */
} HMMViterbiResult;

int hmm_viterbi(const ObservationData *observations,
                const HMMParams *params,
                HMMViterbiResult *result);
void free_hmm_viterbi_result(HMMViterbiResult *result);

#endif
