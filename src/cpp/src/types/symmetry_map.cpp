#include "types/symmetry_map.h"

namespace cpgeo
{
    std::size_t SymmetryMap::row_count() const noexcept
    {
        return column_count == 0 ? 0 : control_point_indices.size() / column_count;
    }
} // namespace cpgeo
