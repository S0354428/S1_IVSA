#ifndef OBS_IO_H
#define OBS_IO_H

#include <stddef.h>

#define OBS_CHANNELS 3

typedef struct {
    int sequence_id;
    int step_index;
    int counts[OBS_CHANNELS];
    double exposure_fraction; /* Preserved for downstream use; inert in v1 emissions. */
} Observation;

typedef struct {
    int sequence_id;
    size_t length;
    Observation *rows;
} ObservationSequence;

typedef struct {
    size_t n_sequences;
    ObservationSequence *sequences;
} ObservationData;

int load_observations_csv(const char *path, ObservationData *out);
void free_observations(ObservationData *data);

#endif
