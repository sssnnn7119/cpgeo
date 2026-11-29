#pragma once

#include "coordinates.h"

#include <vector>

namespace cpgeo
{
    struct TriangleMesh
    {
        std::vector<Point3> vertices;
        std::vector<Triangle> triangles;
    };
} // namespace cpgeo
