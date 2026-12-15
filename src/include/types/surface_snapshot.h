#pragma once

#include "coordinates.h"
#include "surface_options.h"
#include "symmetry_map.h"
#include "triangle_mesh.h"

#include <vector>

namespace cpgeo
{
    struct SurfaceSnapshot
    {
        TriangleMesh m_control_mesh;
        std::vector<Point3> m_reference_nodes; // Unit sphere, indexed like control vertices.
        std::vector<double> m_thresholds;      // One support threshold per reference node.
        SymmetryMap m_symmetry;
        SurfaceOptions m_options;
    };
} // namespace cpgeo
