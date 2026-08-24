#ifndef PARAMS_IO_H
#define PARAMS_IO_H

#include <stddef.h>

#define PARAM_CHANNELS 3

typedef struct {
    int K;
    double *pi;          /* K entries */
    double *transition;  /* K x K, row-major */
    double *mean;        /* K x PARAM_CHANNELS, row-major */
    double *dispersion;  /* K x PARAM_CHANNELS, row-major */
} HMMParams;

int hmm_params_alloc(HMMParams *params, int K);
void free_hmm_params(HMMParams *params);
int generate_default_params(int K, HMMParams *params);
int load_params_csv(const char *path, HMMParams *params);
int save_params_csv(const char *path, const HMMParams *params);

#endif
