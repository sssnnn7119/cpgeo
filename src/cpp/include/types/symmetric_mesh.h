#pragma once

#include "symmetry_map.h"
#include "triangle_mesh.h"

namespace cpgeo
{
    struct SymmetricMesh
    {
        TriangleMesh mesh;
        SymmetryMap correspondence;
    };
} // namespace cpgeo
