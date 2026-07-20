#ifndef SESSION_H
#define SESSION_H

/*
 * session.h
 *
 * Defines the Session struct: one record per subject, per day.
 * This file holds ONLY data — no parsing, no joining, no math.
 * parser.c fills in the .MPC-derived fields; dataset.c fills in
 * the metadata fields (weight, sex, lavage, treatment_group) by
 * joining subjects.csv / daily_metadata.csv onto what parser.c
 * produced.
 */

/* --- Fixed-size limits used throughout the struct --- */
#define SUBJECT_ID_LEN   50   /* e.g. "D1", "D2", ... */
#define DATE_LEN         20   /* e.g. "05/04/26" */

/* Max valid 30-min bins across ANY session type we run: a full
   180-min acquisition session fills all 6; a ~1hr retest/
   reinstatement session that got manually cut short usually only
   fills 3; a ~10-min induction session fills 0 (it never runs long
   enough to close out even one 30-min block). n_bins says how many
   of these N_BINS slots are actually valid for a given Session --
   the rest are left at 0. */
#define N_BINS            6

/* From daily_metadata.csv's session_type column, or (preferably)
   parsed straight out of the filename -- see
   extract_session_type_from_filename() in main.c, which is now the
   primary source since "Acq"/"Ind"/"Ret" is literally embedded in
   every filename. SESSION_TYPE_INDUCTION is appended at the END of
   the enum, rather than inserted next to ACQUISITION, so the
   existing numeric codes for ABSTINENCE/REINSTATEMENT don't shift
   for anything that might already depend on them. UNKNOWN is the
   zero-value default, so a Session that hasn't been labeled yet
   reads as "unknown" rather than silently looking like
   "acquisition." */
typedef enum {
    SESSION_TYPE_UNKNOWN = 0,
    SESSION_TYPE_ACQUISITION,
    SESSION_TYPE_ABSTINENCE,
    SESSION_TYPE_REINSTATEMENT,  /* also covers "retest" (_Ret_ in filenames) */
    SESSION_TYPE_INDUCTION
} SessionType;

typedef struct {
    /* --- Identity --- */
    char subject_id[SUBJECT_ID_LEN];
    char date[DATE_LEN];
    int  box;

    /* --- Metadata (NOT in the .MPC file — filled in by dataset.c) --- */
    double      weight;           /* body weight, from daily_metadata.csv */
    char        sex;               /* 'M' or 'F', from subjects.csv */
    int         cohort;            /* from subjects.csv; -1 = not yet joined */
    int         lavage;            /* 0 or 1; use -1 for NA / not applicable */
    int         treatment_group;   /* 0 = vehicle, 1 = daun02, etc.; -1 = not yet joined */
    int         day_index;         /* day number *within this session_type*; -1 = not yet set */
    SessionType session_type;      /* from the filename (primary) / daily_metadata.csv (fallback) */

    /* --- Session duration (parsed from Start Time: / End Time:) ---
       elapsed_minutes is real wall-clock duration for THIS session,
       computed from the two HH:MM:SS header lines -- not assumed
       from B(1)/session_type. A full, uninterrupted 3-hr acquisition
       day should come out to ~180; a short induction/retest session
       will come out much lower (observed 15-38 min range), which is
       exactly the per-session variability a fixed x3 multiplier
       can't capture. exposure_fraction = elapsed_minutes / 30.0 is
       the offset/exposure term for decode-time rate scaling
       (expected_rate * exposure_fraction), the same idea as an
       offset in a Poisson/NB regression -- this scales the MODEL's
       expected count down to match a short window, rather than
       scaling the short window's observed count up to a full bin.
       Both default to 0.0 until both Start Time: and End Time: have
       been seen for this session; parser.c warns to stderr if a
       session never gets both. */
    double      elapsed_minutes;
    double      exposure_fraction;

    /* --- Behavioral data (from the .MPC file, via parser.c) --- */
    int n_bins;                    /* = Y; number of valid 30-min blocks, max N_BINS */
    int bin_infusions[N_BINS];     /* K, truncated to n_bins */
    int bin_active[N_BINS];        /* L */
    int bin_inactive[N_BINS];      /* M */

    int     n_latencies;      /* = Z; number of valid inter-infusion latencies */
    double *latency;          /* H, truncated array; heap allocated, freed by caller */

    /* --- Session-level cumulative totals (= C(0), D(0), E(0)) ---
       MED-PC updates these on every single infusion/response with a
       plain running counter that doesn't care about 30-min bin
       boundaries. That makes them the ONLY behavioral signal we get
       out of a session that never completes a single bin (a ~10-min
       induction session always has n_bins == 0) -- and they can also
       pick up a few extra events that happened after the LAST
       complete bin but before a session that was manually cut short
       (e.g. a retest/reinstatement day) actually ended. In both
       cases, sum(bin_infusions[0..n_bins-1]) can come in a little
       *under* total_infusions -- that's not a bug, it's the trailing
       partial bin MED-PC never got to close out. For a full,
       uninterrupted acquisition session the two always match
       exactly. These are NOT meant to be fed into the per-bin HMM
       (there's no bin to put them in); treat them as session-level
       summary covariates instead. */
    int total_infusions;            /* = C(0) */
    int total_active_responses;     /* = D(0) */
    int total_inactive_responses;   /* = E(0) */

    /* = W: how many sessions had actually started, within this box's
       "run", by the time the file was saved. Should be 1 for a
       normal single day's session. If this is 0, the box never even
       got past its own start-up handshake that day (equipment fault,
       subject never hooked up, etc.) -- by construction, everything
       above (n_bins, n_latencies, the three totals) will also read
       0 in that case, and it should be treated as a MISSING session,
       not a genuine "the animal did nothing" session (which does
       happen for real, but with n_sessions_started == 1). parser.c
       warns to stderr when it sees the all-zero/W==0 pattern;
       nothing here drops the session automatically -- that's a call
       for whoever assembles the final HMM input to make. */
    int n_sessions_started;
} Session;

#endif /* SESSION_H */
