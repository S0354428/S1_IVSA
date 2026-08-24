#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <dirent.h>
#include <fnmatch.h>
#include "parser.h"
#include "dataset.h"

/* Adjust this if your naming convention changes -- fnmatch uses shell-
   style globs: * matches any run of characters, so this matches
   "Coc_T4_Acq_Day_05.txt", "Coc_T5_Ind_Day_01.txt", "Coc_T5_Ret_Day_01.txt",
   and any further "Coc_T<n>_<Acq|Ind|Ret>_Day_<nn>.txt" cohort you add later,
   regardless of cohort number or session-type abbreviation. */
#define FILENAME_PATTERN "Coc_T*_Day*.txt"

#define MAX_PATH_LEN 1024
#define INITIAL_MASTER_CAPACITY 16

/*
 * extract_day_index()
 *
 * Pulls the day number out of a filename like "Coc_T5_Acq_Day_10.txt"
 * -> 10. This is a text-scraping hack, not a robust parser -- it's
 * here because day_index isn't reliably present *inside* the .MPC
 * file itself (see the architecture notes), so the filename is the
 * only place to get it from right now. Revisit this the moment your
 * naming convention changes.
 *
 * Note this is the day number *within whatever session_type the file
 * is* -- "Coc_T4_Ind_Day_01.txt" and "Coc_T4_Ret_Day_01.txt" are both
 * "Day_01" despite being weeks apart, because induction and
 * retest/reinstatement each restart their own day count at 1. That's
 * exactly why extract_session_type_from_filename() below has to be
 * used alongside this, and why attach_metadata() now joins on
 * session_type too, not just subject_id + day_index.
 */
static int extract_day_index(const char *filename)
{
    const char *day_ptr = strstr(filename, "Day");
    if (day_ptr == NULL) {
        fprintf(stderr, "WARNING: no \"Day\" found in filename \"%s\" -- day_index set to -1\n", filename);
        return -1;
    }
    day_ptr += 3; /* skip past the literal "Day" */

    /* Skip any separator characters between "Day" and the actual digits --
       handles "Day10", "Day_10", "Day-10", "Day 10", etc. */
    while (*day_ptr != '\0' && !isdigit((unsigned char)*day_ptr)) {
        day_ptr++;
    }

    if (*day_ptr == '\0') {
        fprintf(stderr, "WARNING: no digits found after \"Day\" in \"%s\" -- day_index set to -1\n", filename);
        return -1;
    }
    return atoi(day_ptr);
}

/*
 * extract_trial_label()
 *
 * Same idea, but for the trial/cohort label, e.g. "Coc_T5_Acq_Day_10.txt"
 * -> "T5". This is purely for the output CSV (so you can eyeball which
 * cohort a row came from) -- it is NOT stored in the Session struct,
 * since "trial" isn't part of the architecture doc's data model yet.
 */
static void extract_trial_label(const char *filename, char *out, size_t out_size)
{
    const char *t_ptr = strstr(filename, "_T");
    if (t_ptr == NULL) {
        snprintf(out, out_size, "?");
        return;
    }
    t_ptr += 1; /* keep the 'T', skip the leading underscore */
    const char *end = strchr(t_ptr, '_');
    size_t len = end ? (size_t)(end - t_ptr) : strlen(t_ptr);
    if (len >= out_size) len = out_size - 1;
    memcpy(out, t_ptr, len);
    out[len] = '\0';
}

/*
 * extract_session_type_from_filename()
 *
 * Every filename you've sent so far follows
 * "Coc_T<cohort>_<Acq|Ind|Ret>_Day_<nn>.txt" -- the session-type
 * abbreviation sits right after the cohort number. This walks past
 * "_T<digits>_" the same way extract_trial_label() does, then reads
 * the next underscore-delimited token.
 *
 * "Ret" maps onto SESSION_TYPE_REINSTATEMENT (see the comment on
 * that enum value in session.h) rather than a separate RETEST value
 * -- your own message used "retest" and "reinstatement" for the same
 * kind of session, so this keeps them as one bucket. Split it out
 * later if that turns out not to be what you want.
 *
 * This is the PRIMARY source of session_type now (set here, in the
 * per-file loop in main(), before attach_metadata() ever runs);
 * daily_metadata.csv's session_type column is only used as a
 * fallback if a filename can't be parsed. See attach_metadata() in
 * dataset.c for why that matters (Ind and Ret files can share the
 * same day_index).
 */
static SessionType extract_session_type_from_filename(const char *filename)
{
    const char *t_ptr = strstr(filename, "_T");
    if (t_ptr == NULL) {
        fprintf(stderr,
            "WARNING: no \"_T\" found in filename \"%s\" -- session_type set to UNKNOWN\n",
            filename);
        return SESSION_TYPE_UNKNOWN;
    }
    t_ptr += 1; /* now at 'T' */

    const char *after_trial_num = strchr(t_ptr, '_');
    if (after_trial_num == NULL) {
        fprintf(stderr,
            "WARNING: no segment after the trial number in filename \"%s\" "
            "-- session_type set to UNKNOWN\n", filename);
        return SESSION_TYPE_UNKNOWN;
    }
    after_trial_num += 1; /* skip the underscore; now at "Acq"/"Ind"/"Ret" */

    if (strncmp(after_trial_num, "Acq", 3) == 0) return SESSION_TYPE_ACQUISITION;
    if (strncmp(after_trial_num, "Ind", 3) == 0) return SESSION_TYPE_INDUCTION;
    if (strncmp(after_trial_num, "Ret", 3) == 0) return SESSION_TYPE_REINSTATEMENT;

    fprintf(stderr,
        "WARNING: unrecognized session-type abbreviation in filename \"%s\" "
        "(expected \"Acq\", \"Ind\", or \"Ret\" right after the trial number) "
        "-- session_type set to UNKNOWN\n", filename);
    return SESSION_TYPE_UNKNOWN;
}

/* Human-readable label for the CSV, so you don't have to remember
   which integer means what while eyeballing the output. */
static const char *session_type_to_string(SessionType t)
{
    switch (t) {
        case SESSION_TYPE_ACQUISITION:   return "acquisition";
        case SESSION_TYPE_INDUCTION:     return "induction";
        case SESSION_TYPE_ABSTINENCE:    return "abstinence";
        case SESSION_TYPE_REINSTATEMENT: return "reinstatement";
        case SESSION_TYPE_UNKNOWN:
        default:                         return "unknown";
    }
}

int main(int argc, char *argv[])
{
    if (argc != 4) {
        fprintf(stderr,
            "Usage: %s <data_dir> <observations.csv> <metadata.csv>\n"
            "  (expects subjects.csv and daily_metadata.csv inside <data_dir>)\n",
            argv[0]);
        return 1;
    }

    const char *data_dir          = argv[1];
    const char *observations_path = argv[2];
    const char *metadata_path     = argv[3];

    /* subjects.csv and daily_metadata.csv are assumed to live right
       alongside the .txt exports, inside data_dir. If you ever want
       them somewhere else, this is the only place that needs to change. */
    char subjects_path[MAX_PATH_LEN];
    char daily_path[MAX_PATH_LEN];
    snprintf(subjects_path, sizeof(subjects_path), "%s/subjects.csv", data_dir);
    snprintf(daily_path, sizeof(daily_path), "%s/daily_metadata.csv", data_dir);

    DIR *dir = opendir(data_dir);
    if (dir == NULL) {
        fprintf(stderr, "ERROR: could not open directory %s\n", data_dir);
        return 1;
    }

    /* --- Master lists, combining sessions across every matching file ---
       Growable with realloc, same doubling strategy as parser.c.
       source_file / trial are kept as *parallel* arrays (indices line
       up with all_sessions) purely for the output CSV -- they're not
       part of Session because they're filename-derived bookkeeping,
       not real experimental data. */
    int all_capacity = INITIAL_MASTER_CAPACITY;
    int all_count    = 0;

    Session *all_sessions          = malloc((size_t)all_capacity * sizeof(Session));
    char (*source_file)[MAX_PATH_LEN] = malloc((size_t)all_capacity * sizeof(*source_file));
    char (*trial_label)[32]           = malloc((size_t)all_capacity * sizeof(*trial_label));

    if (all_sessions == NULL || source_file == NULL || trial_label == NULL) {
        fprintf(stderr, "ERROR: out of memory allocating master lists\n");
        return 1;
    }

    int n_files = 0;
    struct dirent *entry;

    while ((entry = readdir(dir)) != NULL) {
        if (fnmatch(FILENAME_PATTERN, entry->d_name, 0) != 0) {
            continue; /* doesn't match our naming pattern -- skip it */
        }

        char full_path[MAX_PATH_LEN];
        snprintf(full_path, sizeof(full_path), "%s/%s", data_dir, entry->d_name);

        Session *file_sessions;
        int n = parse_mpc_file(full_path, &file_sessions);
        if (n < 0) {
            fprintf(stderr, "Skipping unreadable file: %s\n", full_path);
            continue;
        }

        int day_index = extract_day_index(entry->d_name);
        char trial[32];
        extract_trial_label(entry->d_name, trial, sizeof(trial));
        SessionType file_session_type = extract_session_type_from_filename(entry->d_name);

        for (int i = 0; i < n; i++) {
            file_sessions[i].day_index    = day_index;
            file_sessions[i].session_type = file_session_type;

            if (all_count == all_capacity) {
                all_capacity *= 2;
                Session *tmp_s = realloc(all_sessions, (size_t)all_capacity * sizeof(Session));
                char (*tmp_f)[MAX_PATH_LEN] = realloc(source_file, (size_t)all_capacity * sizeof(*source_file));
                char (*tmp_t)[32]           = realloc(trial_label, (size_t)all_capacity * sizeof(*trial_label));
                if (tmp_s == NULL || tmp_f == NULL || tmp_t == NULL) {
                    fprintf(stderr, "ERROR: out of memory growing master lists\n");
                    return 1;
                }
                all_sessions = tmp_s;
                source_file  = tmp_f;
                trial_label  = tmp_t;
            }

            /* Shallow struct copy -- this copies the `latency` POINTER,
               not the buffer it points to. That's deliberate: ownership
               of that heap buffer transfers from file_sessions[i] to
               all_sessions[all_count] right here. That's exactly why,
               just below, we free(file_sessions) directly instead of
               calling free_session_array() on it -- the latter would
               free the very latency buffers we just took ownership of,
               leaving all_sessions with dangling pointers. */
            all_sessions[all_count] = file_sessions[i];

            strncpy(source_file[all_count], entry->d_name, MAX_PATH_LEN - 1);
            source_file[all_count][MAX_PATH_LEN - 1] = '\0';
            snprintf(trial_label[all_count], sizeof(trial_label[all_count]), "%s", trial);

            all_count++;
        }

        free(file_sessions); /* just the array -- see ownership note above */
        n_files++;
    }
    closedir(dir);

    if (n_files == 0) {
        fprintf(stderr, "WARNING: no files in %s matched pattern \"%s\"\n", data_dir, FILENAME_PATTERN);
    }
    printf("Parsed %d file(s), %d session(s) total.\n", n_files, all_count);

    /* --- Metadata join --- */
    SubjectTable subjects;
    DailyTable   daily;

    if (load_subject_table(subjects_path, &subjects) != 0) {
        free_session_array(all_sessions, all_count);
        free(source_file);
        free(trial_label);
        return 1;
    }
    if (load_daily_table(daily_path, &daily) != 0) {
        free_subject_table(&subjects);
        free_session_array(all_sessions, all_count);
        free(source_file);
        free(trial_label);
        return 1;
    }

    int matched = attach_metadata(all_sessions, all_count, &subjects, &daily);
    printf("Metadata fully matched: %d / %d session(s).\n", matched, all_count);

    /* --- Split output into two CSV files ---
       observations.csv: lean HMM-ready channels + ordering keys
       metadata.csv: everything else for provenance/post-hoc analysis
       Both files share (sequence_id, step_index) so rows can be joined
       back together later if needed. */
    FILE *obs_out = fopen(observations_path, "w");
    if (obs_out == NULL) {
        fprintf(stderr, "ERROR: could not open %s for writing\n", observations_path);
        free_subject_table(&subjects);
        free_daily_table(&daily);
        free_session_array(all_sessions, all_count);
        free(source_file);
        free(trial_label);
        return 1;
    }
    FILE *meta_out = fopen(metadata_path, "w");
    if (meta_out == NULL) {
        fprintf(stderr, "ERROR: could not open %s for writing\n", metadata_path);
        fclose(obs_out);
        free_subject_table(&subjects);
        free_daily_table(&daily);
        free_session_array(all_sessions, all_count);
        free(source_file);
        free(trial_label);
        return 1;
    }

    fprintf(obs_out,
        "sequence_id,step_index,obs_infusions,obs_active,obs_inactive,exposure_fraction\n");

    fprintf(meta_out,
        "sequence_id,step_index,source_file,trial,subject_id,day_index,session_type,bin,infusions,active,inactive,"
        "total_infusions,total_active,total_inactive,sessions_started,"
        "elapsed_minutes,exposure_fraction,"
        "sex,cohort,treatment_group,weight,lavage\n");

    for (int i = 0; i < all_count; i++) {
        int sequence_id = i;
        Session *s = &all_sessions[i];
        int n_rows = (s->n_bins > 0) ? s->n_bins : 1;

        for (int r = 0; r < n_rows; r++) {
            int step_index = r;
            int bin       = (s->n_bins > 0) ? r : -1;
            int infusions = (s->n_bins > 0) ? s->bin_infusions[r] : 0;
            int active    = (s->n_bins > 0) ? s->bin_active[r]    : 0;
            int inactive  = (s->n_bins > 0) ? s->bin_inactive[r]  : 0;

            /* Same rule build_dataset() uses: n_bins > 0 -> the real
               per-bin value; n_bins == 0 -> the session totals (its
               one synthetic observation). */
            int obs_infusions = (s->n_bins > 0) ? infusions : s->total_infusions;
            int obs_active    = (s->n_bins > 0) ? active    : s->total_active_responses;
            int obs_inactive  = (s->n_bins > 0) ? inactive  : s->total_inactive_responses;

            fprintf(obs_out, "%d,%d,%d,%d,%d,%.4f\n",
                    sequence_id, step_index,
                    obs_infusions, obs_active, obs_inactive,
                    s->exposure_fraction);

            fprintf(meta_out, "%d,%d,%s,%s,%s,%d,%s,%d,%d,%d,%d,%d,%d,%d,%d,%.3f,%.4f,%c,%d,%d,%.1f,%d\n",
                    sequence_id, step_index,
                    source_file[i], trial_label[i], s->subject_id, s->day_index,
                    session_type_to_string(s->session_type),
                    bin, infusions, active, inactive,
                    s->total_infusions, s->total_active_responses, s->total_inactive_responses,
                    s->n_sessions_started,
                    s->elapsed_minutes, s->exposure_fraction,
                    s->sex, s->cohort, s->treatment_group,
                    s->weight, s->lavage);
        }
    }
    fclose(obs_out);
    fclose(meta_out);
    printf("Wrote %s\n", observations_path);
    printf("Wrote %s\n", metadata_path);

    /* --- Build the flattened Dataset too, ready for the HMM later ---
       NOTE: this hands EVERY parsed session to build_dataset(), as
       before -- including induction sessions (T=0, i.e. an empty
       sequence) and any dead/never-started sessions (also T=0). If
       you only want acquisition (and bin-complete retest) sessions
       feeding the HMM, filter all_sessions by session_type and/or
       n_bins > 0 before calling this -- that's a decision for however
       you assemble the final training set, so it's left alone here. */
    Dataset d = build_dataset(all_sessions, all_count);
    printf("Dataset ready: %d sequence(s) for HMM training.\n", d.n_sequences);

    free_dataset(&d);
    free_subject_table(&subjects);
    free_daily_table(&daily);
    free_session_array(all_sessions, all_count);
    free(source_file);
    free(trial_label);

    return 0;
}
