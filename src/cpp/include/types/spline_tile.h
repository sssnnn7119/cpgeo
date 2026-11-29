#pragma once
#include "coordinates.h"
#include <vector>

namespace cpgeo::detail
{
    /// Rectangle on a cube face. Node coordinates use the root face's [0,1] chart.
    struct SplineTile
    {
        Index face{};
        std::array<double, 4> bounds{};
        std::vector<Point2> nodes;
    };
} // namespace cpgeo::detail
