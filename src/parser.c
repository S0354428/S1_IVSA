#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include "parser.h"

/*
 * -------------------------------------------------------------------
 * Internal bookkeeping
 * -------------------------------------------------------------------
 * "static" on a function/variable at file scope means it's private to
 * this .c file -- nothing outside parser.c can see or call it. It's
 * how C does "helper functions the rest of the program shouldn't
 * touch," since C doesn't have real private/public keywords.
 */

#define INITIAL_SESSION_CAPACITY 8
#define INITIAL_LATENCY_CAPACITY 16

/* Which array block we're currently inside, as we scan line by line.
   SEC_C/D/E are new: C, D, and E are small (3-element) arrays whose
   FIRST element -- C(0)/D(0)/E(0) -- is the session's running total
   infusions/active-responses/inactive-responses. We only ever want
   index 0 out of them (see the switch in the row-parsing loop
   below); C(1)/D(1)/E(1)/C(2)/... are a separate, not-reset-between-
   sessions counter in the original MSN program and aren't something
   we want to trust here. */
typedef enum {
    SEC_NONE,
    SEC_C,   /* cumulative infusion total     -> total_infusions (C(0) only) */
    SEC_D,   /* cumulative active total       -> total_active_responses (D(0) only) */
    SEC_E,   /* cumulative inactive total     -> total_inactive_responses (E(0) only) */
    SEC_K,   /* infusions per bin      -> bin_infusions */
    SEC_L,   /* active lever presses   -> bin_active     */
    SEC_M,   /* inactive lever presses -> bin_inactive   */
    SEC_H    /* inter-infusion latency -> latency (dynamic) */
} Section;

static int starts_with(const char *line, const char *prefix)
{
    return strncmp(line, prefix, strlen(prefix)) == 0;
}

/*
 * parse_hms_to_minutes()
 *
 * Parses a "HH:MM:SS" clock-time string (as found after "Start Time:"
 * / "End Time:") into minutes-since-midnight, e.g. "10:00:28" ->
 * 600.4667. Returns 1 on success (writes *out_minutes), 0 if the
 * string doesn't look like HH:MM:SS.
 */
static int parse_hms_to_minutes(const char *s, double *out_minutes)
{
    int h, m, sec;
    if (sscanf(s, "%d:%d:%d", &h, &m, &sec) != 3) {
        return 0;
    }
    *out_minutes = (double)h * 60.0 + (double)m + (double)sec / 60.0;
    return 1;
}

/*
 * classify_letter_line()
 *
 * MED-PC prints single-letter variables two different ways:
 *
 *   "F:       0.000\n"     <- a SCALAR: value on the same line
 *   "K:\n"                 <- an ARRAY HEADER: nothing after the colon;
 *                             the actual data is on the following
 *                             indented "0:  ...", "5:  ...", lines.
 *
 * This function looks at one line and tells the caller which kind it
 * is (if either), without caring yet whether we actually want that
 * letter's data.
 *
 * Returns:
 *   0  -> line doesn't match the "<UPPERCASE LETTER>:" pattern at all
 *         (e.g. "Subject:", "Box:", a data row, blank line, etc.)
 *   1  -> array header (letter written to *out_letter)
 *   2  -> scalar (letter written to *out_letter, value to *out_value)
 */
static int classify_letter_line(const char *line, char *out_letter, double *out_value)
{
    if (!(isupper((unsigned char)line[0]) && line[1] == ':')) {
        return 0;
    }

    *out_letter = line[0];

    const char *rest = line + 2;
    while (isspace((unsigned char)*rest)) rest++;

    if (*rest == '\0') {
        return 1; /* nothing left after the colon -> array header */
    }

    char *endptr;
    double v = strtod(rest, &endptr);
    if (endptr == rest) {
        /* Something followed the colon, but it wasn't a number --
           don't recognize it as either shape. */
        return 0;
    }

    *out_value = v;
    return 2;
}

static void init_session(Session *s)
{
    memset(s, 0, sizeof(*s));
    s->subject_id[0] = '\0';
    s->date[0]        = '\0';
    s->sex             = '?'; /* filled in later by dataset.c */
    s->cohort          = -1;  /* -1 = not yet joined */
    s->lavage          = -1;  /* -1 = not yet known / NA */
    s->treatment_group = -1;
    s->day_index       = -1;
    s->session_type    = SESSION_TYPE_UNKNOWN;
    s->elapsed_minutes  = 0.0;
    s->exposure_fraction = 0.0;
    s->latency         = NULL;
    s->n_latencies     = 0;
    s->n_bins          = 0;
    s->total_infusions           = 0;
    s->total_active_responses    = 0;
    s->total_inactive_responses  = 0;
    s->n_sessions_started         = 0;
}

/*
 * append_latency()
 *
 * Pushes one more value onto a growable double array, doubling its
 * capacity whenever it fills up. This is the manual, C version of
 * what a language like Python does automatically with list.append().
 *
 * *buf and *cap belong to the CALLER (they're the latency buffer for
 * whichever session is currently being parsed) -- we just grow them
 * in place via realloc and hand back the updated pointer/capacity.
 */
static void append_latency(double **buf, int *cap, int count, double value)
{
    if (count >= *cap) {
        int new_cap = (*cap == 0) ? INITIAL_LATENCY_CAPACITY : (*cap * 2);
        double *tmp = realloc(*buf, (size_t)new_cap * sizeof(double));
        if (tmp == NULL) {
            fprintf(stderr, "ERROR: out of memory growing latency buffer\n");
            exit(EXIT_FAILURE);
        }
        *buf = tmp;
        *cap = new_cap;
    }
    (*buf)[count] = value;
}

/*
 * warn_if_session_looks_empty()
 *
 * A session where the box never even got past its own start-up
 * handshake (W=0) reads as *all* zeros -- no bins, no latencies, no
 * infusion/response totals -- which looks identical to "the animal
 * did absolutely nothing" unless you know to check for it. We've
 * actually seen this in real retest data (one box, one day, W=0 and
 * every single field empty), so it's worth flagging loudly rather
 * than silently letting it pass as valid zero-behavior data.
 *
 * Note this is deliberately NOT the same thing as a session that
 * genuinely ran (n_sessions_started == 1) but the subject just never
 * infused or pressed a lever -- that's real data (we've seen that
 * too, in induction) and should NOT trigger this warning.
 */
static void warn_if_session_looks_empty(const Session *s)
{
    if (s->n_sessions_started == 0 &&
        s->n_bins == 0 &&
        s->n_latencies == 0 &&
        s->total_infusions == 0 &&
        s->total_active_responses == 0 &&
        s->total_inactive_responses == 0) {
        fprintf(stderr,
            "WARNING: subject_id=%s date=%s box=%d has W=0 and no data "
            "at all -- this session most likely never ran (equipment "
            "fault, subject not connected, etc.), not a genuine "
            "zero-behavior session. Consider excluding it.\n",
            s->subject_id, s->date, s->box);
    }
}

/*
 * normalize_dead_session_duration()
 *
 * W=0 means the box never actually got past its own start-up
 * handshake -- session.h documents that every behavioral field
 * (n_bins, n_latencies, the three totals) should read 0 in that case,
 * so a dead session is unambiguous downstream. Start Time:/End Time:
 * are still printed in the export even for a session that never
 * really ran, though, so elapsed_minutes/exposure_fraction would
 * otherwise be the ONE field that stays nonzero on an all-zero dead
 * row -- silently breaking that invariant and making a dead session
 * look like a genuine short reinstatement/induction test. Zero them
 * here too so "W=0 -> everything reads 0" stays true.
 */
static void normalize_dead_session_duration(Session *s)
{
    if (s->n_sessions_started == 0) {
        s->elapsed_minutes   = 0.0;
        s->exposure_fraction = 0.0;
    }
}

int parse_mpc_file(const char *filepath, Session **out_sessions)
{
    FILE *fp = fopen(filepath, "r");
    if (fp == NULL) {
        fprintf(stderr, "ERROR opening %s\n", filepath);
        *out_sessions = NULL;
        return -1;
    }

    int capacity = INITIAL_SESSION_CAPACITY;
    int count    = 0;
    Session *sessions = malloc((size_t)capacity * sizeof(Session));
    if (sessions == NULL) {
        fprintf(stderr, "ERROR: out of memory allocating sessions\n");
        fclose(fp);
        *out_sessions = NULL;
        return -1;
    }

    Section section = SEC_NONE;

    /* Per-session latency buffer. Reset every time we start a new
       session (on "Start Date:"), and handed off to sessions[i].latency
       right before we move on to the next one. */
    double *lat_buf           = NULL;
    int     lat_cap           = 0;
    int     lat_hit_terminator = 0;

    /* Holds Start Time: (as minutes-since-midnight) for whatever
       session is currently being parsed, until End Time: shows up and
       we can subtract to get elapsed_minutes. Reset alongside the
       latency buffer whenever a new "Start Date:" begins a session.
       have_start_minutes guards against an End Time: line appearing
       without a preceding Start Time: line (shouldn't happen in these
       files, but don't want to silently compute garbage if it does). */
    double cur_start_minutes  = 0.0;
    int    have_start_minutes = 0;

    char line[512];

    while (fgets(line, sizeof(line), fp)) {

        /* --- 1. New session begins at "Start Date:" ---
           We trigger on this (not "Subject:") because in these files
           Start Date always appears first, and we don't want to lose
           it while there's not yet a session to store it in. */
        if (starts_with(line, "Start Date:")) {

            /* Hand off the previous session's latency buffer before
               we start filling a new one, and check whether it looks
               like it never actually ran. */
            if (count > 0) {
                sessions[count - 1].latency = lat_buf;
                normalize_dead_session_duration(&sessions[count - 1]);
                warn_if_session_looks_empty(&sessions[count - 1]);
            }

            if (count == capacity) {
                capacity *= 2;
                Session *tmp = realloc(sessions, (size_t)capacity * sizeof(Session));
                if (tmp == NULL) {
                    fprintf(stderr, "ERROR: out of memory growing session array\n");
                    free(lat_buf);
                    free_session_array(sessions, count);
                    fclose(fp);
                    *out_sessions = NULL;
                    return -1;
                }
                sessions = tmp;
            }

            init_session(&sessions[count]);
            count++;

            lat_buf = NULL;
            lat_cap = 0;
            lat_hit_terminator = 0;
            section = SEC_NONE;

            cur_start_minutes  = 0.0;
            have_start_minutes = 0;

            sscanf(line, "Start Date: %19s", sessions[count - 1].date);
            continue;
        }

        /* Nothing to do with any line before we've seen a session start
           (e.g. the "File: C:\...\" line at the very top of the export). */
        if (count == 0) continue;

        Session *cur = &sessions[count - 1];

        if (starts_with(line, "Subject:")) {
            sscanf(line, "Subject: %49s", cur->subject_id);
            continue;
        }

        if (starts_with(line, "Box:")) {
            sscanf(line, "Box: %d", &cur->box);
            continue;
        }

        if (starts_with(line, "Start Time:")) {
            const char *rest = line + strlen("Start Time:");
            while (isspace((unsigned char)*rest)) rest++;
            if (parse_hms_to_minutes(rest, &cur_start_minutes)) {
                have_start_minutes = 1;
            } else {
                fprintf(stderr,
                    "WARNING: could not parse \"Start Time:\" line for subject_id=%s date=%s "
                    "-- elapsed_minutes/exposure_fraction will be left at 0\n",
                    cur->subject_id, cur->date);
            }
            continue;
        }

        if (starts_with(line, "End Time:")) {
            const char *rest = line + strlen("End Time:");
            while (isspace((unsigned char)*rest)) rest++;
            double end_minutes;
            if (have_start_minutes && parse_hms_to_minutes(rest, &end_minutes)) {
                double elapsed = end_minutes - cur_start_minutes;
                /* Defensive: none of these sessions are expected to
                   cross midnight, but if End Time: ever comes out
                   "before" Start Time: in clock terms, treat it as a
                   midnight rollover rather than silently producing a
                   negative duration. */
                if (elapsed < 0.0) elapsed += 24.0 * 60.0;
                cur->elapsed_minutes   = elapsed;
                cur->exposure_fraction = elapsed / 30.0;
            } else {
                fprintf(stderr,
                    "WARNING: could not compute elapsed_minutes for subject_id=%s date=%s "
                    "(missing/unparseable Start Time: or End Time:) -- left at 0\n",
                    cur->subject_id, cur->date);
            }
            continue;
        }

        /* --- 2. Single-letter scalar or array-header lines --- */
        char letter;
        double value;
        int kind = classify_letter_line(line, &letter, &value);

        if (kind == 1) {
            /* Array header: decide whether we care about this block. */
            switch (letter) {
                case 'C': section = SEC_C; break;
                case 'D': section = SEC_D; break;
                case 'E': section = SEC_E; break;
                case 'K': section = SEC_K; break;
                case 'L': section = SEC_L; break;
                case 'M': section = SEC_M; break;
                case 'H': section = SEC_H; break;
                default:  section = SEC_NONE; break; /* A, B, etc. */
            }
            continue;
        }

        if (kind == 2) {
            /* Scalar. Y = number of completed bins. W = how many
               sessions have started within this box's run (see
               warn_if_session_looks_empty() for why we track it). Z
               (nominal latency count) is deliberately NOT trusted --
               see the -1.000 sentinel handling below instead. */
            if (letter == 'Y') {
                int n = (int)(value + 0.5); /* round to nearest int */
                if (n > N_BINS) n = N_BINS; /* defensive clamp */
                if (n < 0)      n = 0;
                cur->n_bins = n;
            } else if (letter == 'W') {
                cur->n_sessions_started = (int)(value + 0.5);
            }
            continue;
        }

        /* --- 3. Otherwise, is this an indexed data row inside a
           section we care about? e.g. "     0:    8.000  2.000 ..." --- */
        if (section == SEC_NONE) continue;

        char *ptr = line;
        while (isspace((unsigned char)*ptr)) ptr++;
        if (!isdigit((unsigned char)*ptr)) continue;

        int bin = atoi(ptr);
        char *colon = strchr(ptr, ':');
        if (colon == NULL) continue;
        ptr = colon + 1;

        int offset = 0;
        char *endptr;

        while (*ptr != '\0') {
            double v = strtod(ptr, &endptr);
            if (ptr == endptr) break; /* no more numbers on this line */

            int index = bin + offset;

            switch (section) {
                case SEC_C:
                    if (index == 0) {
                        cur->total_infusions = (int)(v + 0.5);
                    }
                    break;

                case SEC_D:
                    if (index == 0) {
                        cur->total_active_responses = (int)(v + 0.5);
                    }
                    break;

                case SEC_E:
                    if (index == 0) {
                        cur->total_inactive_responses = (int)(v + 0.5);
                    }
                    break;

                case SEC_K:
                    if (index >= 0 && index < N_BINS) {
                        cur->bin_infusions[index] = (int)(v + 0.5);
                    }
                    break;

                case SEC_L:
                    if (index >= 0 && index < N_BINS) {
                        cur->bin_active[index] = (int)(v + 0.5);
                    }
                    break;

                case SEC_M:
                    if (index >= 0 && index < N_BINS) {
                        cur->bin_inactive[index] = (int)(v + 0.5);
                    }
                    break;

                case SEC_H: {
                    /* MED-PC's own seal formula is H(z) = W * (-1) (see
                       S.S.11 in the original program), not a fixed
                       -1.000 -- that's just what it equals for the
                       overwhelmingly common W=1 case. For a session
                       that never started (W=0, see
                       warn_if_session_looks_empty()), the seal comes
                       out to 0.000 instead, which is indistinguishable
                       from "no more real data" only if we check
                       against the right value here instead of
                       hardcoding -1.0. W is always parsed before we
                       reach the H section in every file we've seen, so
                       cur->n_sessions_started is already valid here. */
                    double terminator = -(double)cur->n_sessions_started;
                    if (!lat_hit_terminator) {
                        if (v == terminator) {
                            lat_hit_terminator = 1;
                        } else {
                            append_latency(&lat_buf, &lat_cap, cur->n_latencies, v);
                            cur->n_latencies++;
                        }
                    }
                    break;
                }

                case SEC_NONE:
                default:
                    break;
            }

            offset++;
            ptr = endptr;
        }
    }

    /* Hand off the final session's latency buffer, and check it too --
       there's no subsequent "Start Date:" line to trigger this for the
       last session in the file. */
    if (count > 0) {
        sessions[count - 1].latency = lat_buf;
        normalize_dead_session_duration(&sessions[count - 1]);
        warn_if_session_looks_empty(&sessions[count - 1]);
    }

    fclose(fp);
    *out_sessions = sessions;
    return count;
}

void free_session_array(Session *sessions, int n)
{
    if (sessions == NULL) return;

    for (int i = 0; i < n; i++) {
        free(sessions[i].latency);
        sessions[i].latency = NULL;
    }
    free(sessions);
}
