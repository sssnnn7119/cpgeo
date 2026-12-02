#pragma once

#include "coordinates.h"
#include "../half_edge_mesh.h"

#include <span>

namespace cpgeo
{
    struct MeshView
    {
        std::span<const Point3> m_vertices;
        const HalfEdgeMesh &m_topology;
    };
} // namespace cpgeo
