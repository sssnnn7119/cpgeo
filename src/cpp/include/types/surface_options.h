#pragma once

#include <cstddef>

namespace cpgeo
{
    struct SurfaceOptions
    {
        std::size_t m_influence_count = 20; // In [1, number of control points).
    };
} // namespace cpgeo
