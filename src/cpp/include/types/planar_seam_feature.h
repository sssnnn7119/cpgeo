#pragma once

#include "coordinates.h"

namespace cpgeo::detail
{
    /// Supported source plane and the sharpest adjacent source crease.
    struct PlanarSeamFeature
    {
        Point3 m_normal{};
        double m_offset = 0.;
        double m_crease_cosine = 0.;
    };
} // namespace cpgeo::detail
