#pragma once

#include <cstddef>

namespace cpgeo
{
    struct SymmetryRotationalOptions
    {
        std::size_t m_periods = 2; // Rotation about the physical Z axis.
    };
} // namespace cpgeo
