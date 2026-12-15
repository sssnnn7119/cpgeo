#pragma once

#include "coordinates.h"

#include <array>
#include <cstddef>
#include <vector>

namespace cpgeo
{
    struct SplinePatch
    {
        // Clamped bicubic. Each break list includes 0 and 1; end multiplicity
        // is four, interior multiplicity one. Pole count per axis is breaks.size()+2.
        std::vector<double> m_u_breaks;
        std::vector<double> m_v_breaks;
        std::vector<Point3> m_poles;                // [u][v], v varies fastest.
        Index m_root_face = 0;                      // +X, -X, +Y, -Y, +Z, -Z in chart coordinates.
        std::array<double, 4> m_bounds{0, 1, 0, 1}; // [u_min, u_max, v_min, v_max] on root face.
        std::size_t m_source_node_count = 0;
    };
} // namespace cpgeo
