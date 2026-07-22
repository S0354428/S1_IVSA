#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dirent.h>
#include "include/session.h"
#include "include/parser.h"

#define DATA_DIR "data/"
#define MAX_FILES 256
#define MAX_PATH 512

static int ends_with_txt(const char *filename) {
    const char *ext = strrchr(filename, '.');
    return ext && strcmp(ext, ".txt") == 0;
}

static int is_coc_file(const char *filename) {
    return strncmp(filename, "Coc", 3) == 0;
}

/* Shared dating logic -- mirrors main.c */
static int extract_day_index(const char *filename)
{
    const char *day_ptr = strstr(filename, "Day");
    if (day_ptr == NULL) return -1;
    day_ptr += 3;
    while (*day_ptr != '\0' && !isdigit((unsigned char)*day_ptr)) day_ptr++;
    if (*day_ptr == '\0') return -1;
    return atoi(day_ptr);
}

static SessionType extract_session_type_from_filename(const char *filename)
{
    const char *t_ptr = strstr(filename, "_T");
    if (t_ptr == NULL) return SESSION_TYPE_UNKNOWN;
    t_ptr += 1;
    const char *after_trial_num = strchr(t_ptr, '_');
    if (after_trial_num == NULL) return SESSION_TYPE_UNKNOWN;
    after_trial_num += 1;
    if (strncmp(after_trial_num, "Acq", 3) == 0) return SESSION_TYPE_ACQUISITION;
    if (strncmp(after_trial_num, "Ind", 3) == 0) return SESSION_TYPE_INDUCTION;
    if (strncmp(after_trial_num, "Ret", 3) == 0) return SESSION_TYPE_REINSTATEMENT;
    return SESSION_TYPE_UNKNOWN;
}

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

static void write_latency_csv(FILE *out, const Session *s) {
    if (s->n_latencies > 0 && s->latency) {
        double cumulative = 0.0;
        const char *session_type_str = session_type_to_string(s->session_type);
        for (int i = 0; i < s->n_latencies; i++) {
            double interval = s->latency[i];
            cumulative += interval;
            fprintf(out, "%s,%s,%d,%s,%d,%.3f,%.3f\n",
                    s->subject_id, s->date, s->box, session_type_str,
                    i + 1, interval, cumulative);
        }
    }
}

static int process_files(const char *output_csv) {
    DIR *dir;
    struct dirent *entry;
    char filepath[MAX_PATH];
    char *files[MAX_FILES];
    int file_count = 0;
    
    dir = opendir(DATA_DIR);
    if (!dir) {
        fprintf(stderr, "Cannot open directory: %s\n", DATA_DIR);
        return 1;
    }
    
    while ((entry = readdir(dir)) != NULL && file_count < MAX_FILES) {
        if (is_coc_file(entry->d_name) && ends_with_txt(entry->d_name)) {
            files[file_count] = strdup(entry->d_name);
            if (!files[file_count]) {
                fprintf(stderr, "strdup failed\n");
                closedir(dir);
                for (int i = 0; i < file_count; i++) free(files[i]);
                return 1;
            }
            file_count++;
        }
    }
    closedir(dir);
    
    // Sort files for consistent processing
    for (int i = 0; i < file_count - 1; i++) {
        for (int j = i + 1; j < file_count; j++) {
            if (strcmp(files[i], files[j]) > 0) {
                char *tmp = files[i];
                files[i] = files[j];
                files[j] = tmp;
            }
        }
    }
    
    printf("Found %d Coc* data files\n", file_count);
    
    FILE *out = fopen(output_csv, "w");
    if (!out) {
        fprintf(stderr, "Cannot open output file: %s\n", output_csv);
        for (int i = 0; i < file_count; i++) free(files[i]);
        return 1;
    }
    
    // Write CSV header with descriptive session_type label
    fprintf(out, "subject_id,date,box,session_type,infusion_number,interval_minutes,cumulative_minutes\n");
    
    for (int i = 0; i < file_count; i++) {
        snprintf(filepath, MAX_PATH, "%s%s", DATA_DIR, files[i]);
        
        Session *sessions = NULL;
        int n_sessions = parse_mpc_file(filepath, &sessions);
        
        if (n_sessions > 0) {
            int day_index = extract_day_index(files[i]);
            SessionType file_session_type = extract_session_type_from_filename(files[i]);
            
            for (int s = 0; s < n_sessions; s++) {
                sessions[s].day_index = day_index;
                sessions[s].session_type = file_session_type;
                write_latency_csv(out, &sessions[s]);
            }
            free_session_array(sessions, n_sessions);
        } else {
            fprintf(stderr, "Failed to parse: %s\n", filepath);
        }
        
        free(files[i]);
    }
    
    fclose(out);
    printf("Wrote latency data to %s\n", output_csv);
    return 0;
}

int main(int argc, char *argv[]) {
    if (argc != 2) {
        fprintf(stderr, "Usage: %s <output.csv>\n", argv[0]);
        return 1;
    }
    return process_files(argv[1]);
}
