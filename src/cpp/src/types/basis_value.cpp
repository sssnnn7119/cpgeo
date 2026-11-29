#include "types/basis_value.h"

namespace cpgeo
{
    std::size_t BasisValue::query_count() const noexcept
    {
        return query_point_offsets.empty() ? 0 : query_point_offsets.size() - 1;
    }

    std::size_t BasisValue::nonzero_count() const noexcept
    {
        return control_indices.size();
    }
} // namespace cpgeo
