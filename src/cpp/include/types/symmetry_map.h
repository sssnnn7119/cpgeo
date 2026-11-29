#pragma once

#include "coordinates.h"

#include <cstddef>
#include <vector>

namespace cpgeo
{
    struct SymmetryMap
    {
        std::size_t m_column_count = 0;             // Two for mirror, periods for rotation, zero for an empty map.
        std::vector<Index> m_control_point_indices; // [group,member] in the associated control mesh.

        /// Counts complete symmetry groups.
        ///
        /// @return The number of groups, or zero for an empty map.
        [[nodiscard]] std::size_t row_count() const noexcept;
    };
} // namespace cpgeo
