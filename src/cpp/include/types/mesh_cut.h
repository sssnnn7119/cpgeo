#pragma once

#include "triangle_mesh.h"

namespace cpgeo::detail
{
    /// Compact submesh of selected source faces with a two-way control index map.
    struct MeshCut
    {
        TriangleMesh m_mesh;
        std::vector<Index> m_source_indices; // Source control for each local vertex.
        std::vector<Index> m_local_indices;  // Local vertex or -1 for each source control.
    };
}
