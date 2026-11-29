#pragma once

#include "coordinates.h"
#include "support_cell.h"
#include <vector>

namespace cpgeo::detail
{
    struct SupportIndexImpl
    {
        std::vector<Point3> m_nodes;
        std::vector<double> m_radii;
        std::vector<double> m_squared_radii;
        std::vector<SupportCell> m_cells;
        std::vector<Index> m_leaf_indices;
    };
} // namespace cpgeo::detail
