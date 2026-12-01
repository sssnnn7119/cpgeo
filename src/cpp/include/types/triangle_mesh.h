#pragma once

#include "coordinates.h"

#include <vector>

namespace cpgeo
{
    struct TriangleMesh
    {
        std::vector<Point3> m_vertices;
        std::vector<Triangle> m_triangles;
    };
} // namespace cpgeo
