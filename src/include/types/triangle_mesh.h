#pragma once

#include "coordinates.h"
#include "../half_edge_mesh.h"

#include <vector>
#include <utility>

namespace cpgeo
{
    struct TriangleMesh
    {
        std::vector<Point3> m_vertices;
        HalfEdgeMesh m_topology;

        /// Creates an empty mesh for staged construction.
        TriangleMesh() = default;

        /// Imports owned coordinates and indexed faces once at a mesh creation boundary.
        /// @param[in] p_vertices Owned physical or reference coordinates.
        /// @param[in] p_triangles Owned oriented input faces.
        TriangleMesh(std::vector<Point3> p_vertices, std::vector<Triangle> p_triangles)
            : m_vertices(std::move(p_vertices)), m_topology(m_vertices.size(), std::move(p_triangles)) {}

        /// Transfers coordinates and an existing topology without rebuilding adjacency.
        /// @param[in] p_vertices Owned coordinates in topology vertex order.
        /// @param[in] p_topology Owned half-edge connectivity.
        TriangleMesh(std::vector<Point3> p_vertices, HalfEdgeMesh p_topology)
            : m_vertices(std::move(p_vertices)), m_topology(std::move(p_topology)) {}
    };
} // namespace cpgeo
