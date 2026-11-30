#pragma once

#include "planar_seam_feature.h"

#include <vector>

namespace cpgeo::detail
{
    /// Radian and cosine search preferences for one candidate, relaxed across seam attempts.
    struct StitchingLimits
    {
        double m_minimum_angle = 0.;
        double m_normal_cosine = -1.;
        bool m_prefer_smooth = false;
        std::vector<PlanarSeamFeature> m_planar_features;
        bool m_preserve_fixed_connectivity = true;
    };
} // namespace cpgeo::detail
