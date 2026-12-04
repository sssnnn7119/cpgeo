#pragma once

#include "axial_chart.h"
#include "spline_patch.h"

#include <optional>
#include <vector>

namespace cpgeo
{
    struct SplineFit
    {
        std::vector<SplinePatch> m_patches;
        std::optional<AxialChart> m_chart; // Empty for a standard cube-sphere chart.
        double m_max_error = 0.0;
        double m_rms_error = 0.0;
        double m_max_seam_angle_deg = 0.0;
    };
} // namespace cpgeo
