#include <stdio.h>
#include <string.h>
#include "parser.h"

// Helper to extract just the filename without the full folder path
const char* get_basename(const char* path) {
    const char* base = strrchr(path, '/');
    const char* base_win = strrchr(path, '\\');
    if (base) return base + 1;
    if (base_win) return base_win + 1;
    return path;
}

int main(int argc, char *argv[])
{
    Session rats[MAX_SESSIONS];

    if(argc < 2)
    {
        fprintf(stderr, "Usage: %s file1.txt file2.txt ...\n", argv[0]);
        return 1;
    }

    // 1. Print the CSV Header exactly once
    printf("Filename,Subject,Bin,Active,Inactive,Infusions\n");

    // 2. Loop through every file passed in the command line arguments
    for(int f = 1; f < argc; f++)
    {
        int total = read_all_sessions(argv[f], rats);

        if(total < 0)
        {
            // Print errors to stderr so they don't end up in your CSV file
            fprintf(stderr, "Skipping file (read error): %s\n", argv[f]);
            continue; 
        }

        const char* fname = get_basename(argv[f]);

        // 3. Print the time series data for each rat in this specific file
        for(int i = 0; i < total; i++)
        {
            // Cap the output to a maximum of 6 bins (bins 0 through 5)
            // 6 bins * 30 mins = 180 min session
            int output_bins = rats[i].num_bins;
            if (output_bins > 6) {
                output_bins = 6;
            }

            for(int j = 0; j < output_bins; j++)
            {
                printf("%s,%s,%d,%.0f,%.0f,%.0f\n",
                    fname,
                    rats[i].subject,
                    j,
                    rats[i].active[j],
                    rats[i].inactive[j],
                    rats[i].infusions[j]
                );
            }
        }
    }

    return 0;
}
