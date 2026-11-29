#pragma once

#include "coordinates.h"
#include "triangle_mesh.h"

#include <vector>

namespace cpgeo::detail
{
    struct MirrorHalf
    {
        TriangleMesh mesh;
        std::vector<Index> boundary_loop; // Local indices of the retained half.
    };
} // namespace cpgeo::detail
