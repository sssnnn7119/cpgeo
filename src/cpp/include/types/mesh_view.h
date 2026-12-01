#pragma once

#include "coordinates.h"

#include <span>

namespace cpgeo
{
    struct MeshView
    {
        std::span<const Point3> m_vertices;
        std::span<const Triangle> m_triangles;
    };
} // namespace cpgeo
