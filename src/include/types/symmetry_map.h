#pragma once

#include "coordinates.h"
#include <vector>

namespace cpgeo
{
    /// Group actions on a particular control mesh, in its final vertex numbering.
    struct SymmetryMap
    {
        std::vector<std::array<Index, 3>> m_relations; ///< Primary, image, transform index.
        std::vector<std::array<double, 16>> m_transforms; ///< Shared row-major homogeneous isometries.
        std::size_t m_fixed_count = 0; ///< Fixed controls occupy [0, m_fixed_count).
        void copy_images(std::vector<Point3> &p_vertices) const;
    };
}
