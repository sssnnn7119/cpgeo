#pragma once

#include <numbers>

namespace cpgeo
{
    /// Shared soft targets for triangle angles, adjacent normals and physical edge lengths.
    struct MeshQualityOptions
    {
        double m_minimum_angle = std::numbers::pi / 1800.; ///< Preferred minimum angle in radians.
        double m_normal_cosine = -0.8660254037844386; ///< Cosine of the preferred maximum normal angle.
        double m_target_edge_length = 0.; ///< Physical spacing; zero selects angle and normal terms.
        bool m_balance_slivers = false; ///< Smoothly limit the angle cost during symmetric reconstruction.
    };
} // namespace cpgeo
