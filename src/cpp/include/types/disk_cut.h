#pragma once

#include "coordinates.h"

#include <cstdint>
#include <vector>

namespace cpgeo::detail
{
    struct DiskCut
    {
        std::vector<std::uint8_t> m_inside;
        std::vector<Index> m_boundary; // Ordered vertices of the common loop.
    };
} // namespace cpgeo::detail
