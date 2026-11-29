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
        TriangleMesh control_mesh;
        std::vector<Point3> reference_nodes; // Unit sphere, indexed like control vertices.
        std::vector<double> thresholds;      // One support threshold per reference node.
        SymmetryMap symmetry;
        SurfaceOptions options;
    };
} // namespace cpgeo
