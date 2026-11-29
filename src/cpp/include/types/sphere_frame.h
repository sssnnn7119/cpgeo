#pragma once

#include "coordinates.h"

namespace cpgeo
{
    // Orthonormal axes of a stereographic chart in unit-sphere coordinates.
    struct SphereFrame
    {
        Point3 tangent{1, 0, 0};
        Point3 bitangent{0, 1, 0};
        Point3 pole{0, 0, 1};
    };
} // namespace cpgeo
