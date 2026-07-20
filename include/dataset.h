#ifndef DATASET_H
#define DATASET_H

#include "session.h"

// K (infusions), L (active lever), M (inactive lever)
// want O(i, d, t) = [K, L, M] -- unless we add latency later
#define N_CHANNELS 3

// Dataset
//
// flattened numeric input table for the NB-HMM. One "sequence" here
// is one Session is one (subject, day) pair
typedef struct {
    int      n_sequences;   // how many sequences / Sessions
    int     *seq_length;    // seq_length[i] = number of valid bins in sequence i
    double **observations;  // observations[i][bin * N_CHANNELS + channel]
                             // channel 0 = infusions (K)
                             // channel 1 = active lever (L)
                             // channel 2 = inactive lever (M)
    Session *meta;          // NOT owned -- alias back into the Session array
                             // passed to build_dataset(). See ownership note below.
} Dataset;

/* build_dataset()
 *
 * Turns an already-parsed array of Session structs into the flattened
 * Dataset the HMM code will train on.
 *
 * Ownership:
 *      - 'sessions' must stay alive for as long as the Dataset is being used,
 *        since d.meta just points back into it -- build_dataset() does not
 *        copy or take ownership of 'sessions'.
 *      - free_dataset() only frees what build_dataset() itself allocated
 *        (seq_length, observations). Still have to call free_session_array()
 *        on 'sessions' separately when you're done with both.
 */
Dataset build_dataset(Session *sessions, int n_sessions);

// Frees seq_length and observations. Does not touch d->meta or 'sessions'.
void free_dataset(Dataset *d);


/* ------------------------------------------------------------------
 * Metadata join
 * ------------------------------------------------------------------
 * subjects.csv and daily_metadata.csv have different keys and
 * different columns (Section 6.2 / 6.3 of the architecture doc), so
 * they get separate tables and separate loaders rather than one
 * generic "metadata" blob. Step 2 joins SubjectTable by subject_id
 * alone; step 3 joins DailyTable by subject_id AND day_index together.
 */

// One row of subjects.csv: subject_id,sex,cohort,treatment_group
typedef struct {
    char subject_id[SUBJECT_ID_LEN];
    char sex;
    int  cohort;
    int  treatment_group;   // 0 = vehicle, 1 = daun02
} SubjectRecord;

typedef struct {
    int            n_subjects;
    SubjectRecord *records;
} SubjectTable;

// One row of daily_metadata.csv: subject_id,day_index,session_type,body_weight,lavage_status
typedef struct {
    char        subject_id[SUBJECT_ID_LEN];
    int         day_index;
    SessionType session_type;
    double      body_weight;
    int         lavage_status;   // -1 = NA
} DailyRecord;

typedef struct {
    int          n_records;
    DailyRecord *records;
} DailyTable;

// Loaders: read a CSV, allocate and fill *out. Return 0 on success, -1 on error.
int load_subject_table(const char *csv_path, SubjectTable *out);
int load_daily_table(const char *csv_path, DailyTable *out);

// Free what the loaders allocated.
void free_subject_table(SubjectTable *t);
void free_daily_table(DailyTable *t);

/* attach_metadata()
 *
 * Joins subjects (by subject_id) and daily (by subject_id + day_index
 * + session_type) onto each Session in place. sessions[i].day_index
 * and sessions[i].session_type must already be set before calling
 * this -- attach_metadata() only reads them, it doesn't invent them.
 * Returns the number of sessions that got a full match in both
 * tables, so you can sanity-check nothing silently dropped (e.g. a
 * subject_id typo in one of the CSVs).
 */
int attach_metadata(Session *sessions, int n_sessions,
                     const SubjectTable *subjects,
                     const DailyTable *daily);

#endif // DATASET_H
