#pragma once
#include "coordinates.h"
#include <vector>

namespace cpgeo::detail
{
    /// Local spring problem. Movable vertices precede its read-only boundary.
    struct SmoothingPatch
    {
        std::vector<Index> m_vertex_indices;
        std::size_t m_active_count{};
        std::vector<std::array<Index, 2>> m_edges;
        std::vector<Triangle> m_faces;
        std::vector<Index> m_source_faces;
        double m_volume_budget6{};
    };
} // namespace cpgeo::detail
