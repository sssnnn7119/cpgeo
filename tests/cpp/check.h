#pragma once

#include <stdio.h>
#include <stdlib.h>

/* Keep checks active under NDEBUG and report the failed expression to CTest. */
#define CHECK(expr) do { if (!(expr)) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr); \
    exit(EXIT_FAILURE); \
} } while (0)
