#pragma once

#include "coordinates.h"

namespace cpgeo
{
    // Orthonormal axes of a stereographic chart in unit-sphere coordinates.
    struct SphereFrame
    {
        Point3 m_tangent{1, 0, 0};
        Point3 m_bitangent{0, 1, 0};
        Point3 m_pole{0, 0, 1};
    };
} // namespace cpgeo
