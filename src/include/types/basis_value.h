#pragma once

#include "coordinates.h"

#include <cstddef>
#include <vector>

namespace cpgeo
{
    // Query i occupies [m_query_point_offsets[i], m_query_point_offsets[i+1]).
    // All orders share these entries. The last offset is K = m_control_indices.size().
    // Requested fields have K, 2*K and 4*K scalars, with UV axes in row-major order.
    struct BasisValue
    {
        std::vector<std::size_t> m_query_point_offsets{0};
        std::vector<Index> m_control_indices;
        std::vector<double> m_value;
        std::vector<double> m_first;
        std::vector<double> m_second;

        /// Counts query rows from their CSR offsets.
        ///
        /// @return The number of queries, including rows with zero active controls.
        [[nodiscard]] std::size_t query_count() const noexcept;

        /// Counts the stored control entries.
        ///
        /// @return The total number of active control indices across all query rows.
        [[nodiscard]] std::size_t nonzero_count() const noexcept;
    };
} // namespace cpgeo
