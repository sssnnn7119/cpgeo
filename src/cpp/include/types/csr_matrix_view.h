#pragma once

#include "coordinates.h"

#include <cstddef>
#include <span>

namespace cpgeo
{
    // Square sparse system. Row i occupies [row_offsets[i], row_offsets[i+1]).
    struct CsrMatrixView
    {
        std::span<const std::size_t> row_offsets;
        std::span<const Index> column_indices;
        std::span<const double> values;
    };
} // namespace cpgeo
