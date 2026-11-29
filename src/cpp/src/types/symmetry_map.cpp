#include "types/symmetry_map.h"

namespace cpgeo
{
    std::size_t SymmetryMap::row_count() const noexcept
    {
        return m_column_count == 0 ? 0 : m_control_point_indices.size() / m_column_count;
    }
} // namespace cpgeo
