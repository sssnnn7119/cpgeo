#pragma once

#include "coordinates.h"

#include <vector>

namespace cpgeo
{
    /// Physical transformations and anchors of a combined mirror/rotation constraint.
    struct SymmetryGroup
    {
        std::vector<AffineTransform> m_generators;
        double m_spacing = 1.;
        std::vector<Index> m_fixed_control_indices;
        bool m_replicate_primary = false;
        Point3 m_primary_direction{1., .3535533905932738, .24743582965269675};
        double m_min_triangle_angle_degrees = .1;
        double m_max_normal_angle_degrees = 150.;
    };
} // namespace cpgeo
