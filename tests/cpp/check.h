#pragma once

#include <stdio.h>
#include <stdlib.h>

/* Keep checks active under NDEBUG and report the failed expression to CTest. */
#define CHECK(p_condition) do { if (!(p_condition)) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #p_condition); \
    exit(EXIT_FAILURE); \
} } while (0)
