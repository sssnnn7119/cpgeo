#pragma once

#include "triangle_mesh.h"

namespace cpgeo::detail
{
    /// Source vertices and complete faces retained inside one fundamental region.
    struct SymmetryPatch
    {
        TriangleMesh m_mesh;
        std::vector<Index> m_source_indices;
        /// Preferred prescribed connections crossing the cut, indexed in deterministic copy numbering.
        std::vector<Triangle> m_fixed_triangles;
        /// Directed source edges bounding omitted triangles: start, end, neighboring group element.
        std::vector<std::array<Index, 3>> m_boundary_edges;
        /// Primary vertices whose source fan reaches a wall: vertex, neighboring group element.
        std::vector<std::array<Index, 2>> m_corner_neighbors;
    };
} // namespace cpgeo::detail
