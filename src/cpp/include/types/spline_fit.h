#pragma once

#include "axial_chart.h"
#include "spline_patch.h"

#include <optional>
#include <vector>

namespace cpgeo
{
    struct SplineFit
    {
        std::vector<SplinePatch> patches;
        std::optional<AxialChart> chart; // Empty for a standard cube-sphere chart.
        double max_error = 0.0;
        double rms_error = 0.0;
        double max_seam_angle_deg = 0.0;
    };
} // namespace cpgeo
