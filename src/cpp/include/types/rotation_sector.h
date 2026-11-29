#pragma once

#include "coordinates.h"
#include "triangle_mesh.h"

#include <vector>

namespace cpgeo::detail
{
    struct RotationSector
    {
        TriangleMesh m_mesh;
        std::vector<Index> m_left_seam;
        std::vector<Index> m_right_seam;
        double m_mean_edge_length = 0; // Mean physical edge length of the complete source mesh.
    };
} // namespace cpgeo::detail
