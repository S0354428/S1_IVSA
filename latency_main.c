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

static void print_latency_minutes(const Session *s) {
    printf("Subject: %s, Date: %s, Box: %d, Type: %d\n",
           s->subject_id, s->date, s->box, s->session_type);
    
    if (s->n_latencies > 0 && s->latency) {
        double cumulative = 0.0;
        printf("  Infusion # | Interval (min) | Cumulative (min)\n");
        printf("  -----------|----------------|------------------\n");
        for (int i = 0; i < s->n_latencies; i++) {
            double interval = s->latency[i];
            cumulative += interval;
            printf("  %11d | %14.3f | %16.3f\n", i + 1, interval, cumulative);
        }
    } else {
        printf("  No latency data (H array empty or not parsed)\n");
    }
    printf("\n");
}

static int process_files(void) {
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
    printf("==========================================\n");
    
    for (int i = 0; i < file_count; i++) {
        snprintf(filepath, MAX_PATH, "%s%s", DATA_DIR, files[i]);
        
        Session *sessions = NULL;
        int n_sessions = parse_mpc_file(filepath, &sessions);
        
        if (n_sessions > 0) {
            for (int s = 0; s < n_sessions; s++) {
                print_latency_minutes(&sessions[s]);
            }
            free_session_array(sessions, n_sessions);
        } else {
            fprintf(stderr, "Failed to parse: %s\n", filepath);
        }
        
        free(files[i]);
    }
    
    return 0;
}

int main(int argc, char *argv[]) {
    (void)argc;
    (void)argv;
    return process_files();
}
