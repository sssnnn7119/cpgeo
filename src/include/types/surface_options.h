#pragma once

#include "symmetry_group.h"
#include <cstddef>

namespace cpgeo
{
    struct SurfaceOptions
    {
        std::size_t m_influence_count = 20; // In [1, number of control points).
        SymmetryGroup m_constraints{};
    };
} // namespace cpgeo
