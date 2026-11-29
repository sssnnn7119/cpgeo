#pragma once

#include "coordinates.h"
#include "support_cell.h"
#include <vector>

namespace cpgeo::detail
{
    struct SupportIndexImpl
    {
        std::vector<Point3> nodes;
        std::vector<double> radii;
        std::vector<double> squared_radii;
        std::vector<SupportCell> cells;
        std::vector<Index> leaf_indices;
    };
} // namespace cpgeo::detail
