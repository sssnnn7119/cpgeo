#pragma once

#include "coordinates.h"

#include <cstdint>
#include <vector>

namespace cpgeo::detail
{
    struct DiskCut
    {
        std::vector<std::uint8_t> inside;
        std::vector<Index> boundary; // Ordered vertices of the common loop.
    };
} // namespace cpgeo::detail
