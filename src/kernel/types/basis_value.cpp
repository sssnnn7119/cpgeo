#include "types/basis_value.h"

namespace cpgeo
{
    std::size_t BasisValue::query_count() const noexcept
    {
        return m_query_point_offsets.empty() ? 0 : m_query_point_offsets.size() - 1;
    }

    std::size_t BasisValue::nonzero_count() const noexcept
    {
        return m_control_indices.size();
    }
} // namespace cpgeo
