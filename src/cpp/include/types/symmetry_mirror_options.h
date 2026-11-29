#pragma once

#include "mirror_plane.h"

namespace cpgeo
{
    struct SymmetryMirrorOptions
    {
        MirrorPlane m_plane = MirrorPlane::yz;
        double m_plane_offset = 0.0; // Coordinate along the positive plane normal.
        bool m_keep_positive = true;
    };
} // namespace cpgeo
