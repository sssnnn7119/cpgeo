#pragma once

#include "coordinates.h"
#include <vector>

namespace cpgeo
{
    /// Group actions on a particular control mesh, in its final vertex numbering.
    struct SymmetryMap
    {
        std::vector<std::array<Index, 3>> m_relations; ///< Primary, image, transform index.
        std::vector<AffineTransform> m_transforms; ///< Shared row-major affine isometries.
        std::size_t m_fixed_count = 0; ///< Fixed controls occupy [0, m_fixed_count).

        /// Updates symmetry images from the primary positions.
        /// @param[in,out] p_vertices Physical coordinates in orbit numbering.
        /// @param[in] p_include_fixed Whether a forced edit also updates fixed orbits.
        void copy_images(std::vector<Point3> &p_vertices, bool p_include_fixed) const;
    };
}
