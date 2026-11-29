#pragma once

#include <cstddef>

namespace cpgeo::detail
{
    // A branch owns eight consecutive child slots; a leaf owns an index range.
    struct SupportCell
    {
        std::size_t m_first_child = 0;
        std::size_t m_begin = 0;
        std::size_t m_end = 0;
    };
} // namespace cpgeo::detail
