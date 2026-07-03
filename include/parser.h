#ifndef PARSER_H
#define PARSER_H

#define MAX_BINS 500
#define MAX_SESSIONS 100

typedef struct
{
    char subject[50];
    
    int num_bins;
    int num_intervals;
    int hit_h_terminator; // Flag to stop reading H after -1.000

    double infusions[MAX_BINS];
    double active[MAX_BINS];
    double inactive[MAX_BINS];
    double inter_infusion[MAX_BINS];

} Session;

int read_all_sessions(char filename[], Session sessions[]);

#endif