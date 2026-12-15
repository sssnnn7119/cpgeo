#pragma once

#include "../types/coordinates.h"
#include <cstddef>

namespace cpgeo::utils
{
    /// Builds a reflection in the plane dot(unit(normal), point) = offset.
    /// @param[in] p_normal Finite nonzero physical plane normal.
    /// @param[in] p_offset Signed plane distance from the origin in model units.
    /// @return Row-major homogeneous reflection matrix.
    /// @throws std::invalid_argument A direction, offset or resulting coefficient is invalid.
    [[nodiscard]] std::array<double, 16> symmetry_mirror_plane(const Point3 &p_normal, double p_offset);

    /// Builds a reflection in a plane perpendicular to a coordinate axis.
    /// @param[in] p_axis Normal axis, with X = 0, Y = 1 and Z = 2.
    /// @param[in] p_offset Plane coordinate in model units.
    /// @return Row-major homogeneous reflection matrix.
    /// @throws std::invalid_argument The axis, offset or resulting coefficient is invalid.
    [[nodiscard]] std::array<double, 16> symmetry_mirror_axis(std::size_t p_axis, double p_offset);

    /// Builds one positive right-hand rotation step for a cyclic symmetry.
    /// @param[in] p_direction Finite nonzero physical rotation-axis direction.
    /// @param[in] p_point Any finite physical point on the rotation axis.
    /// @param[in] p_periods Number of equal sectors per revolution, at least two.
    /// @return Row-major homogeneous matrix rotating by 2*pi/periods radians.
    /// @throws std::invalid_argument The direction, point, period or resulting coefficient is invalid.
    [[nodiscard]] std::array<double, 16> symmetry_rotation(const Point3 &p_direction, const Point3 &p_point,
                                                           std::size_t p_periods);

    /// Builds one cyclic rotation step about a coordinate-axis direction.
    /// @param[in] p_axis Direction axis, with X = 0, Y = 1 and Z = 2.
    /// @param[in] p_point Any finite physical point on the rotation axis.
    /// @param[in] p_periods Number of equal sectors per revolution, at least two.
    /// @return Row-major homogeneous cyclic generator.
    /// @throws std::invalid_argument The axis, point, period or resulting coefficient is invalid.
    [[nodiscard]] std::array<double, 16> symmetry_rotation_axis(std::size_t p_axis, const Point3 &p_point,
                                                                std::size_t p_periods);
} // namespace cpgeo::utils
