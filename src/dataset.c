#define _POSIX_C_SOURCE 200809L  /* makes strcasecmp visible under -std=c11 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>   /* strcasecmp */
#include <ctype.h>
#include "dataset.h"

#define INITIAL_TABLE_CAPACITY 8

/* ------------------------------------------------------------------
 * build_dataset() / free_dataset()  -- unchanged in spirit from before,
 * just renamed seq_lengths -> seq_length to match dataset.h
 * ------------------------------------------------------------------ */

Dataset build_dataset(Session *sessions, int n_sessions)
{
    Dataset d;
    memset(&d, 0, sizeof(d));

    d.n_sequences = n_sessions;
    d.meta        = sessions; /* alias only -- see ownership note in dataset.h */

    if (n_sessions <= 0) {
        return d;
    }

    d.seq_length   = malloc((size_t)n_sessions * sizeof(int));
    d.observations = malloc((size_t)n_sessions * sizeof(double *));
    if (d.seq_length == NULL || d.observations == NULL) {
        fprintf(stderr, "ERROR: out of memory in build_dataset()\n");
        exit(EXIT_FAILURE);
    }

    for (int i = 0; i < n_sessions; i++) {
        int T = sessions[i].n_bins;

        /* A short session (induction, or a retest/reinstatement day
           cut short before it closed out one full 30-min block) has
           T == 0 here -- Y never incremented, so K/L/M were never
           written. Previously that meant seq_length[i] == 0 and
           observations[i] == NULL: an EMPTY sequence, so no matter
           what total_infusions/total_active/total_inactive or
           elapsed_minutes/exposure_fraction said, this session
           contributed literally nothing to decode. That's the actual
           reason short-session data wasn't "coming through" -- it's
           not a CSV formatting issue, it's that the flattened
           Dataset (this function's output, which is what decode
           actually reads) dropped these sessions entirely.

           Fix: give a T==0 session exactly ONE synthetic observation
           built from the session-level running totals (C(0)/D(0)/
           E(0)), instead of zero observations. This one synthetic
           step stands for the WHOLE partial session, not a full
           30-min bin -- decode-time code MUST scale its expected
           rate by this session's exposure_fraction (available via
           d.meta[i].exposure_fraction, since meta aliases back to
           the original Session array) rather than treating it like
           a normal 30-min bin_infusions/bin_active/bin_inactive
           entry. A genuinely dead/never-started session (W==0) still
           gets a [0,0,0] synthetic bin here, which is harmless since
           its totals are already all zero (see
           normalize_dead_session_duration() in parser.c) -- callers
           should still exclude n_sessions_started==0 rows before
           decoding, same as always. */
        if (T == 0) {
            d.seq_length[i] = 1;
            double *row = malloc((size_t)N_CHANNELS * sizeof(double));
            if (row == NULL) {
                fprintf(stderr, "ERROR: out of memory in build_dataset() (sequence %d)\n", i);
                exit(EXIT_FAILURE);
            }
            row[0] = (double)sessions[i].total_infusions;
            row[1] = (double)sessions[i].total_active_responses;
            row[2] = (double)sessions[i].total_inactive_responses;
            d.observations[i] = row;
            continue;
        }

        d.seq_length[i] = T;

        double *row = malloc((size_t)(T * N_CHANNELS) * sizeof(double));
        if (row == NULL) {
            fprintf(stderr, "ERROR: out of memory in build_dataset() (sequence %d)\n", i);
            exit(EXIT_FAILURE);
        }
        for (int t = 0; t < T; t++) {
            row[t * N_CHANNELS + 0] = (double)sessions[i].bin_infusions[t];
            row[t * N_CHANNELS + 1] = (double)sessions[i].bin_active[t];
            row[t * N_CHANNELS + 2] = (double)sessions[i].bin_inactive[t];
        }
        d.observations[i] = row;
    }

    return d;
}

void free_dataset(Dataset *d)
{
    if (d == NULL) return;

    if (d->observations != NULL) {
        for (int i = 0; i < d->n_sequences; i++) {
            free(d->observations[i]);
        }
        free(d->observations);
    }
    free(d->seq_length);

    d->observations = NULL;
    d->seq_length   = NULL;
    d->meta         = NULL;
    d->n_sequences  = 0;
}


/* ------------------------------------------------------------------
 * Small CSV helpers (private to this file)
 * ------------------------------------------------------------------
 * These CSVs are simple: no quoted fields, no embedded commas. So a
 * plain strtok-on-comma split is enough -- nowhere near the state
 * machine parser.c needed for the fixed-width .MPC format.
 */

/* Copies src into dst (a fixed-size char array), trimming leading/
   trailing whitespace, and always null-terminating within `dst_size`. */
static void copy_trimmed(char *dst, size_t dst_size, const char *src)
{
    while (isspace((unsigned char)*src)) src++;

    size_t len = strlen(src);
    while (len > 0 && isspace((unsigned char)src[len - 1])) len--;

    if (len >= dst_size) len = dst_size - 1;
    memcpy(dst, src, len);
    dst[len] = '\0';
}

/* Recognizes both the original vocabulary (acquisition/abstinence/
   reinstatement) and the two new session types now showing up in the
   file names: "induction" and "retest" (the latter maps onto the
   same SESSION_TYPE_REINSTATEMENT bucket as "reinstatement" -- your
   own message used the two terms interchangeably, so this keeps
   daily_metadata.csv and the filenames talking about the same thing;
   split them into their own enum value later if that turns out to be
   wrong). */
static SessionType parse_session_type(const char *s)
{
    if (strcmp(s, "acquisition")   == 0) return SESSION_TYPE_ACQUISITION;
    if (strcmp(s, "induction")     == 0) return SESSION_TYPE_INDUCTION;
    if (strcmp(s, "abstinence")    == 0) return SESSION_TYPE_ABSTINENCE;
    if (strcmp(s, "reinstatement") == 0) return SESSION_TYPE_REINSTATEMENT;
    if (strcmp(s, "retest")        == 0) return SESSION_TYPE_REINSTATEMENT;
    return SESSION_TYPE_UNKNOWN;
}

/* "vehicle" -> 0, "daun02" -> 1, anything else -> -1 (unrecognized) */
static int parse_treatment_group(const char *s)
{
    if (strcmp(s, "vehicle") == 0) return 0;
    if (strcmp(s, "daun02")  == 0) return 1;
    return -1;
}

/* "NA" (any case) -> -1, otherwise parses as an int */
static int parse_lavage(const char *s)
{
    if (strcasecmp(s, "NA") == 0) return -1;
    return atoi(s);
}


/* ------------------------------------------------------------------
 * load_subject_table()  --  subjects.csv: subject_id,sex,cohort,treatment_group
 * ------------------------------------------------------------------ */
int load_subject_table(const char *csv_path, SubjectTable *out)
{
    FILE *fp = fopen(csv_path, "r");
    if (fp == NULL) {
        fprintf(stderr, "ERROR opening %s\n", csv_path);
        return -1;
    }

    int capacity = INITIAL_TABLE_CAPACITY;
    int count = 0;
    SubjectRecord *records = malloc((size_t)capacity * sizeof(SubjectRecord));
    if (records == NULL) {
        fprintf(stderr, "ERROR: out of memory in load_subject_table()\n");
        fclose(fp);
        return -1;
    }

    char line[512];
    int is_header = 1;

    while (fgets(line, sizeof(line), fp)) {
        if (is_header) { is_header = 0; continue; } /* skip "subject_id,sex,..." */

        /* Skip blank lines (e.g. trailing newline at end of file) */
        char *p = line;
        while (isspace((unsigned char)*p)) p++;
        if (*p == '\0') continue;

        char *subject_id_s     = strtok(line, ",");
        char *sex_s             = strtok(NULL, ",");
        char *cohort_s          = strtok(NULL, ",");
        char *treatment_group_s = strtok(NULL, ",\r\n");

        if (subject_id_s == NULL || sex_s == NULL || cohort_s == NULL || treatment_group_s == NULL) {
            fprintf(stderr, "WARNING: skipping malformed line in %s: %s", csv_path, line);
            continue;
        }

        if (count == capacity) {
            capacity *= 2;
            SubjectRecord *tmp = realloc(records, (size_t)capacity * sizeof(SubjectRecord));
            if (tmp == NULL) {
                fprintf(stderr, "ERROR: out of memory growing subject table\n");
                free(records);
                fclose(fp);
                return -1;
            }
            records = tmp;
        }

        SubjectRecord *r = &records[count];
        copy_trimmed(r->subject_id, SUBJECT_ID_LEN, subject_id_s);

        char sex_trimmed[8];
        copy_trimmed(sex_trimmed, sizeof(sex_trimmed), sex_s);
        r->sex = sex_trimmed[0];

        char cohort_trimmed[16];
        copy_trimmed(cohort_trimmed, sizeof(cohort_trimmed), cohort_s);
        r->cohort = atoi(cohort_trimmed);

        char tg_trimmed[16];
        copy_trimmed(tg_trimmed, sizeof(tg_trimmed), treatment_group_s);
        r->treatment_group = parse_treatment_group(tg_trimmed);

        count++;
    }

    fclose(fp);
    out->n_subjects = count;
    out->records    = records;
    return 0;
}

void free_subject_table(SubjectTable *t)
{
    if (t == NULL) return;
    free(t->records);
    t->records    = NULL;
    t->n_subjects = 0;
}


/* ------------------------------------------------------------------
 * load_daily_table()  --  daily_metadata.csv:
 *   subject_id,day_index,session_type,body_weight,lavage_status
 * ------------------------------------------------------------------ */
int load_daily_table(const char *csv_path, DailyTable *out)
{
    FILE *fp = fopen(csv_path, "r");
    if (fp == NULL) {
        fprintf(stderr, "ERROR opening %s\n", csv_path);
        return -1;
    }

    int capacity = INITIAL_TABLE_CAPACITY;
    int count = 0;
    DailyRecord *records = malloc((size_t)capacity * sizeof(DailyRecord));
    if (records == NULL) {
        fprintf(stderr, "ERROR: out of memory in load_daily_table()\n");
        fclose(fp);
        return -1;
    }

    char line[512];
    int is_header = 1;

    while (fgets(line, sizeof(line), fp)) {
        if (is_header) { is_header = 0; continue; }

        char *p = line;
        while (isspace((unsigned char)*p)) p++;
        if (*p == '\0') continue;

        char *subject_id_s   = strtok(line, ",");
        char *day_index_s     = strtok(NULL, ",");
        char *session_type_s  = strtok(NULL, ",");
        char *body_weight_s   = strtok(NULL, ",");
        char *lavage_status_s = strtok(NULL, ",\r\n");

        if (subject_id_s == NULL || day_index_s == NULL || session_type_s == NULL ||
            body_weight_s == NULL || lavage_status_s == NULL) {
            fprintf(stderr, "WARNING: skipping malformed line in %s: %s", csv_path, line);
            continue;
        }

        if (count == capacity) {
            capacity *= 2;
            DailyRecord *tmp = realloc(records, (size_t)capacity * sizeof(DailyRecord));
            if (tmp == NULL) {
                fprintf(stderr, "ERROR: out of memory growing daily table\n");
                free(records);
                fclose(fp);
                return -1;
            }
            records = tmp;
        }

        DailyRecord *r = &records[count];
        copy_trimmed(r->subject_id, SUBJECT_ID_LEN, subject_id_s);

        char day_trimmed[16];
        copy_trimmed(day_trimmed, sizeof(day_trimmed), day_index_s);
        r->day_index = atoi(day_trimmed);

        char type_trimmed[32];
        copy_trimmed(type_trimmed, sizeof(type_trimmed), session_type_s);
        r->session_type = parse_session_type(type_trimmed);

        char weight_trimmed[32];
        copy_trimmed(weight_trimmed, sizeof(weight_trimmed), body_weight_s);
        r->body_weight = atof(weight_trimmed);

        char lavage_trimmed[16];
        copy_trimmed(lavage_trimmed, sizeof(lavage_trimmed), lavage_status_s);
        r->lavage_status = parse_lavage(lavage_trimmed);

        count++;
    }

    fclose(fp);
    out->n_records = count;
    out->records   = records;
    return 0;
}

void free_daily_table(DailyTable *t)
{
    if (t == NULL) return;
    free(t->records);
    t->records   = NULL;
    t->n_records = 0;
}


/* ------------------------------------------------------------------
 * attach_metadata()
 * ------------------------------------------------------------------
 * Linear search per session against both tables. These tables are
 * small (subjects x days, not bins x subjects x days), so this is
 * plenty fast -- no need for a hash map here.
 *
 * IMPORTANT: the daily-table join now matches on subject_id AND
 * day_index AND session_type, not just subject_id + day_index.
 * Reason: your own filenames restart day numbering per session type
 * (Coc_T4_Ind_Day_01.txt and Coc_T4_Ret_Day_01.txt are BOTH "Day_01",
 * for the same cohort, on genuinely different calendar dates). A
 * subject_id+day_index-only join would silently match whichever
 * daily_metadata.csv row happened to come first for that pair,
 * potentially attaching an induction day's weight/lavage to a
 * retest session (or vice versa). session_type on each Session is
 * expected to already be set (from the filename, in main.c) before
 * this function runs; a daily_metadata.csv row with a blank/
 * unrecognized session_type column is still allowed to match on
 * subject_id + day_index alone, so partially-filled-in metadata
 * doesn't break entirely.
 */
int attach_metadata(Session *sessions, int n_sessions,
                     const SubjectTable *subjects,
                     const DailyTable *daily)
{
    int n_fully_matched = 0;

    for (int i = 0; i < n_sessions; i++) {
        Session *s = &sessions[i];
        int matched_subject = 0;
        int matched_daily    = 0;

        for (int j = 0; j < subjects->n_subjects; j++) {
            if (strcmp(s->subject_id, subjects->records[j].subject_id) == 0) {
                s->sex             = subjects->records[j].sex;
                s->cohort          = subjects->records[j].cohort;
                s->treatment_group = subjects->records[j].treatment_group;
                matched_subject = 1;
                break;
            }
        }

        for (int j = 0; j < daily->n_records; j++) {
            const DailyRecord *rec = &daily->records[j];

            int subject_matches = (strcmp(s->subject_id, rec->subject_id) == 0);
            int day_matches      = (s->day_index == rec->day_index);
            int type_matches     = (s->session_type == SESSION_TYPE_UNKNOWN) ||
                                    (rec->session_type == SESSION_TYPE_UNKNOWN) ||
                                    (s->session_type == rec->session_type);

            if (subject_matches && day_matches && type_matches) {
                s->weight = rec->body_weight;
                s->lavage = rec->lavage_status;

                /* Filename parsing (main.c) is the primary source for
                   session_type; only fall back to the CSV's value if
                   the filename couldn't be parsed. */
                if (s->session_type == SESSION_TYPE_UNKNOWN) {
                    s->session_type = rec->session_type;
                }

                matched_daily = 1;
                break;
            }
        }

        if (!matched_subject) {
            fprintf(stderr, "WARNING: no subjects.csv entry for subject_id=%s\n", s->subject_id);
        }
        if (!matched_daily) {
            fprintf(stderr, "WARNING: no daily_metadata.csv entry for subject_id=%s day_index=%d session_type=%d\n",
                    s->subject_id, s->day_index, (int)s->session_type);
        }
        if (matched_subject && matched_daily) {
            n_fully_matched++;
        }
    }

    return n_fully_matched;
}
