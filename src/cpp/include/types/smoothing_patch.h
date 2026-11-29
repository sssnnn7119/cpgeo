#pragma once
#include "coordinates.h"
#include <vector>

namespace cpgeo::detail
{
    /// Local spring problem. Movable vertices precede its read-only boundary.
    struct SmoothingPatch
    {
        std::vector<Index> ids;
        std::size_t active_count{};
        std::vector<std::array<Index, 2>> edges;
        std::vector<Triangle> faces;
        std::vector<Index> source_faces;
        double volume_budget6{};
    };
} // namespace cpgeo::detail
