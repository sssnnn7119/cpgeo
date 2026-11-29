#pragma once

#include "../types/coordinates.h"
#include "../types/sphere_frame.h"

#include <span>

namespace cpgeo::utils
{
    /// Chooses a local stereographic frame for a patch solve.
    ///
    /// @param[in] p_movable_vertices Unit-sphere vertices that the patch optimizer may move.
    /// @return An orthonormal frame with its pole away from the movable vertices.
    [[nodiscard]] SphereFrame choose_patch_frame(std::span<const Point3> p_movable_vertices);

    /// Projects a unit vector into a local stereographic chart.
    ///
    /// @param[in] p_point Unit-sphere query point distinct from the chart pole.
    /// @param[in] p_frame Orthonormal axes and projection pole defining the local stereographic
    ///     chart.
    /// @return The two chart coordinates in the tangent and bitangent directions.
    [[nodiscard]] Point2 project_to_chart(const Point3 &p_point, const SphereFrame &p_frame);

    /// Lifts local stereographic coordinates to the reference sphere.
    ///
    /// @param[in] p_chart_coordinates Coordinate pair in the supplied local chart.
    /// @param[in] p_frame Orthonormal axes and projection pole defining the local stereographic
    ///     chart.
    /// @return A unit vector in the reference sphere coordinate system.
    [[nodiscard]] Point3 lift_from_chart(const Point2 &p_chart_coordinates, const SphereFrame &p_frame);
} // namespace cpgeo::utils
