#pragma once
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// All numeric arrays are contiguous row-major doubles. Inputs and outputs must
// not alias. Status 0 means success, 1 invalid input, 2 a resource failure.
int vl_version(void);

// One prior close followed by a multiple of 60 rows of (close, turnover,
// buy turnover). Output consists of 12 doubles per hour in features.COLUMNS order.
int vl_hours(const double* inputs, size_t rows, double* out, size_t capacity);

// One owner per stream. Dispose the stream after a resource failure.
// A NaN consumes a time slot without entering the distribution.
// The seven outputs per row are in ascending quantile order from design.json.
void* vl_create(size_t window, size_t minimum);
void vl_destroy(void* stream);
int vl_update(void* stream, const double* values, size_t n, double* out, size_t capacity);

// Allocator requests made by the active stream's ring and ordered tree.
// Does not include caller buffers, allocator metadata or the fixed-size object.
int vl_stats(const void* stream, size_t* live, size_t* peak, size_t* allocations);

#ifdef __cplusplus
}
#endif
