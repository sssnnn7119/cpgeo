#pragma once

namespace cpgeo
{
    /// Shared soft targets for triangle angles, adjacent normals and physical edge lengths.
    struct MeshQualityOptions
    {
        double m_minimum_angle = 0.; ///< Preferred minimum angle in radians.
        double m_normal_cosine = -1.; ///< Cosine of the preferred maximum normal angle.
        double m_target_edge_length = 0.; ///< Physical spacing; zero selects shape and normal terms.
    };
} // namespace cpgeo
