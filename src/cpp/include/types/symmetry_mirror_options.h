#pragma once

#include "mirror_plane.h"

namespace cpgeo
{
    struct SymmetryMirrorOptions
    {
        MirrorPlane plane = MirrorPlane::yz;
        double plane_offset = 0.0; // Coordinate along the positive plane normal.
        bool keep_positive = true;
    };
} // namespace cpgeo
