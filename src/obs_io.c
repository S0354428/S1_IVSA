#define _POSIX_C_SOURCE 200809L

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include "obs_io.h"

static void clear_data(ObservationData *data)
{
    data->n_sequences = 0;
    data->sequences = NULL;
}

static char *trim(char *s)
{
    while (isspace((unsigned char)*s)) s++;
    char *end = s + strlen(s);
    while (end > s && isspace((unsigned char)end[-1])) *--end = '\0';
    return s;
}

static void remove_line_ending(char *s)
{
    size_t length = strlen(s);
    while (length > 0 && (s[length - 1] == '\n' || s[length - 1] == '\r')) {
        s[--length] = '\0';
    }
}

static int parse_long_field(const char *text, long *value)
{
    char *end;
    errno = 0;
    long v = strtol(text, &end, 10);
    if (errno != 0 || end == text || *trim(end) != '\0') return -1;
    *value = v;
    return 0;
}

static int parse_double_field(const char *text, double *value)
{
    char *end;
    errno = 0;
    double v = strtod(text, &end);
    if (errno != 0 || end == text || *trim(end) != '\0' || !isfinite(v)) return -1;
    *value = v;
    return 0;
}

static int sequence_seen(const ObservationData *data, int sequence_id)
{
    for (size_t i = 0; i < data->n_sequences; i++) {
        if (data->sequences[i].sequence_id == sequence_id) return 1;
    }
    return 0;
}

void free_observations(ObservationData *data)
{
    if (data == NULL) return;
    for (size_t i = 0; i < data->n_sequences; i++) {
        free(data->sequences[i].rows);
    }
    free(data->sequences);
    clear_data(data);
}

int load_observations_csv(const char *path, ObservationData *out)
{
    if (out == NULL) return -1;
    clear_data(out);

    FILE *fp = fopen(path, "r");
    if (fp == NULL) {
        fprintf(stderr, "ERROR: cannot open observations CSV '%s'\n", path);
        return -1;
    }

    char *line = NULL;
    size_t capacity = 0;
    ssize_t line_number = 0;
    if (getline(&line, &capacity, fp) < 0) {
        fprintf(stderr, "ERROR: observations CSV '%s' is empty\n", path);
        fclose(fp);
        return -1;
    }
    line_number++;
    remove_line_ending(line);
    if (strcmp(line,
               "sequence_id,step_index,obs_infusions,obs_active,obs_inactive,exposure_fraction") != 0) {
        fprintf(stderr, "ERROR: invalid observations header in '%s'\n", path);
        free(line);
        fclose(fp);
        return -1;
    }

    size_t seq_capacity = 0;
    int previous_sequence = 0;
    int have_previous = 0;
    int previous_step = 0;
    size_t current_index = 0;
    while (getline(&line, &capacity, fp) >= 0) {
        line_number++;
        char *text = trim(line);
        if (*text == '\0') continue;

        char *fields[OBS_CHANNELS + 3];
        size_t n_fields = 0;
        char *saveptr = NULL;
        for (char *field = strtok_r(text, ",", &saveptr);
             field != NULL && n_fields < OBS_CHANNELS + 3;
             field = strtok_r(NULL, ",", &saveptr)) {
            fields[n_fields++] = trim(field);
        }
        if (n_fields != OBS_CHANNELS + 3 || strtok_r(NULL, ",", &saveptr) != NULL) {
            fprintf(stderr, "ERROR: line %zd in '%s' must contain exactly 6 fields\n",
                    line_number, path);
            goto fail;
        }

        long sequence_id, step_index, counts[OBS_CHANNELS];
        double exposure;
        if (parse_long_field(fields[0], &sequence_id) != 0 ||
            parse_long_field(fields[1], &step_index) != 0 ||
            parse_long_field(fields[2], &counts[0]) != 0 ||
            parse_long_field(fields[3], &counts[1]) != 0 ||
            parse_long_field(fields[4], &counts[2]) != 0 ||
            parse_double_field(fields[5], &exposure) != 0 ||
            sequence_id < 0 || sequence_id > INT_MAX ||
            step_index < 0 || step_index > INT_MAX ||
            counts[0] < 0 || counts[1] < 0 || counts[2] < 0 ||
            exposure < 0.0) {
            fprintf(stderr, "ERROR: invalid value on line %zd in '%s'\n", line_number, path);
            goto fail;
        }

        if (!have_previous || (int)sequence_id != previous_sequence) {
            if (have_previous && sequence_seen(out, (int)sequence_id)) {
                fprintf(stderr, "ERROR: sequence_id %ld reappears after another sequence "
                                "on line %zd in '%s'\n", sequence_id, line_number, path);
                goto fail;
            }
            if (out->n_sequences == seq_capacity) {
                size_t new_capacity = seq_capacity == 0 ? 8 : seq_capacity * 2;
                ObservationSequence *tmp = realloc(
                    out->sequences, new_capacity * sizeof(*tmp));
                if (tmp == NULL) {
                    fprintf(stderr, "ERROR: out of memory reading '%s'\n", path);
                    goto fail;
                }
                out->sequences = tmp;
                seq_capacity = new_capacity;
            }
            current_index = out->n_sequences++;
            out->sequences[current_index].sequence_id = (int)sequence_id;
            out->sequences[current_index].length = 0;
            out->sequences[current_index].rows = NULL;
            previous_sequence = (int)sequence_id;
            previous_step = -1;
            have_previous = 1;
        }

        if ((int)step_index <= previous_step) {
            fprintf(stderr, "ERROR: step_index must increase within sequence %ld "
                            "(line %zd in '%s')\n", sequence_id, line_number, path);
            goto fail;
        }
        ObservationSequence *sequence = &out->sequences[current_index];
        size_t new_length = sequence->length + 1;
        Observation *tmp = realloc(sequence->rows, new_length * sizeof(*tmp));
        if (tmp == NULL) {
            fprintf(stderr, "ERROR: out of memory reading '%s'\n", path);
            goto fail;
        }
        sequence->rows = tmp;
        Observation *row = &sequence->rows[sequence->length++];
        row->sequence_id = (int)sequence_id;
        row->step_index = (int)step_index;
        row->counts[0] = (int)counts[0];
        row->counts[1] = (int)counts[1];
        row->counts[2] = (int)counts[2];
        row->exposure_fraction = exposure;
        previous_step = (int)step_index;
    }

    if (ferror(fp) || out->n_sequences == 0) {
        fprintf(stderr, "ERROR: failed reading observations CSV '%s'\n", path);
        goto fail;
    }
    free(line);
    fclose(fp);
    return 0;

fail:
    free(line);
    fclose(fp);
    free_observations(out);
    return -1;
}
