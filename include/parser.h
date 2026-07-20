#ifndef PARSER_H
#define PARSER_H

#include "session.h"

/*
 * Program to parse our raw medpc data
 *
 * Ownership / memory:
 * 	This function allocates *out_sessions on the heap. It also
 * 	allocates a -> latency array (heap) for ecah parsed session that
 * 	had H-array data. The caller owns all of that memory and must
 * 	release it with free_session_array() when done. 
 *
 * Returns:
 * 	The number of sessions parsed (>=0) on success, or -1 if the
 * 	file could not be opened. 
 */

int parse_mpc_file(const char *filepath, Session **out_sessions);

// free_session_array()
// Releases everything parse_mpc_file() allocated for these n
// sessions

void free_session_array(Session *sessions, int n);

#endif //PARSER_H
