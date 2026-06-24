#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include "parser.h"

void initialize_session(Session *s)
{
    strcpy(s->subject, "");
    s->num_bins = 0;
    s->num_intervals = 0;
    s->hit_h_terminator = 0;

    for(int i = 0; i < MAX_BINS; i++)
    {
        s->infusions[i] = 0.0;
        s->active[i] = 0.0;
        s->inactive[i] = 0.0;
        s->inter_infusion[i] = 0.0;
    }
}

int read_all_sessions(char filename[], Session sessions[])
{
    FILE *fp = fopen(filename, "r");
    if(fp == NULL)
    {
        printf("ERROR opening %s\n", filename);
        return -1;
    }

    char line[512];
    int current = -1;
    char section = 0;

    while(fgets(line, sizeof(line), fp))
    {
        // 1. Find the Subject line
        if(strncmp(line, "Subject:", 8) == 0)
        {
            current++;
            if(current >= MAX_SESSIONS) break;

            initialize_session(&sessions[current]);
            sscanf(line, "Subject: %49s", sessions[current].subject);
            section = 0;
            continue;
        }

        if(current < 0) continue;

        // 2. Identify array headers (e.g., "K:")
        if(line[0] >= 'A' && line[0] <= 'Z' && line[1] == ':') 
        {
            if (strncmp(line, "K:", 2) == 0) { section = 'K'; continue; }
            if (strncmp(line, "L:", 2) == 0) { section = 'L'; continue; }
            if (strncmp(line, "M:", 2) == 0) { section = 'M'; continue; }
            if (strncmp(line, "H:", 2) == 0) { section = 'H'; continue; }
            
            // If it's an array we don't care about, ignore subsequent lines
            section = 0; 
            continue;
        }

        // Skip lines if we aren't in a targeted array block
        if(section == 0) continue;

        // 3. Parse Med-PC indexed rows (e.g., "  5:   1.000 2.000 ...")
        char *ptr = line;
        while(isspace((unsigned char)*ptr)) ptr++;
        if(!isdigit((unsigned char)*ptr)) continue;

        int bin = atoi(ptr);
        char *colon = strchr(ptr, ':');
        if(colon == NULL) continue;

        ptr = colon + 1;
        int offset = 0;
        char *endptr;

        // robust double parsing loop
        while(*ptr != '\0')
        {
            double value = strtod(ptr, &endptr);
            if(ptr == endptr) break; // No more numbers on this line

            int index = bin + offset;
            
            if(index < MAX_BINS)
            {
                if(section == 'K') {
                    sessions[current].infusions[index] = value;
                    if(index + 1 > sessions[current].num_bins) sessions[current].num_bins = index + 1;
                } 
                else if(section == 'L') {
                    sessions[current].active[index] = value;
                    if(index + 1 > sessions[current].num_bins) sessions[current].num_bins = index + 1;
                } 
                else if(section == 'M') {
                    sessions[current].inactive[index] = value;
                    if(index + 1 > sessions[current].num_bins) sessions[current].num_bins = index + 1;
                } 
                else if(section == 'H') {
                    // Check for the Med-PC array terminator
                    if(value == -1.0) {
                        sessions[current].hit_h_terminator = 1;
                    } 
                    else if(!sessions[current].hit_h_terminator) {
                        sessions[current].inter_infusion[index] = value;
                        if(index + 1 > sessions[current].num_intervals) sessions[current].num_intervals = index + 1;
                    }
                }
            }
            offset++;
            ptr = endptr;
        }
    }

    fclose(fp);
    return current + 1;
}