#pragma once
#include "coordinates.h"
#include <vector>

namespace cpgeo::detail
{
    /// Rectangle on a cube face. Node coordinates use the root face's [0,1] chart.
    struct SplineTile
    {
        Index m_face{};
        std::array<double, 4> m_bounds{};
        std::vector<Point2> m_nodes;
    };
} // namespace cpgeo::detail
