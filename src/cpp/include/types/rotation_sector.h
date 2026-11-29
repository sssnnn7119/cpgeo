#pragma once

#include "coordinates.h"
#include "triangle_mesh.h"

#include <vector>

namespace cpgeo::detail
{
    struct RotationSector
    {
        TriangleMesh mesh;
        std::vector<Index> left_seam;
        std::vector<Index> right_seam;
        double mean_edge_length = 0; // Mean physical edge length of the complete source mesh.
    };
} // namespace cpgeo::detail
