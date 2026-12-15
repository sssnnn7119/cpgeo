#pragma once

#include "symmetry_map.h"
#include "triangle_mesh.h"

namespace cpgeo
{
    struct SymmetricMesh
    {
        TriangleMesh m_mesh;
        SymmetryMap m_correspondence;
    };
} // namespace cpgeo
