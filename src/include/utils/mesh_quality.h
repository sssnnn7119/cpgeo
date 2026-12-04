#pragma once

#include "../types/coordinates.h"
#include "../types/mesh_quality_options.h"

#include <span>

namespace cpgeo::utils
{
    /// Measures the smallest physical triangle angle using a scale-normalized area determinant.
    /// @param[in] p_vertices Physical positions indexed by the triangle.
    /// @param[in] p_triangle Oriented triangle with valid vertex indices.
    /// @return Minimum angle in radians, or zero for a degenerate triangle.
    [[nodiscard]] double triangle_minimum_angle(std::span<const Point3> p_vertices,
                                                const Triangle &p_triangle);

    /// Scores a face by inverse squared minimum angle, preferred-angle deficit and long edges.
    /// @param[in] p_vertices Physical positions indexed by the triangle.
    /// @param[in] p_triangle Candidate triangle with valid vertex indices.
    /// @param[in] p_options Shared soft targets; target spacing uses the physical position units.
    /// @return Additive cost, at least one; infinity denotes a degenerate face.
    [[nodiscard]] double triangle_quality_cost(std::span<const Point3> p_vertices,
                                               const Triangle &p_triangle,
                                               const MeshQualityOptions &p_options = {});

    /// Scores unit-normal difference, opposing normals and soft angular overshoot across an edge.
    /// @param[in] p_vertices Physical positions indexed by both faces.
    /// @param[in] p_first First consistently oriented face.
    /// @param[in] p_second Second consistently oriented face.
    /// @param[in] p_options Shared soft angular targets.
    /// @return Additive nonnegative cost, finite for nondegenerate fully folded faces.
    [[nodiscard]] double normal_difference_cost(std::span<const Point3> p_vertices,
                                                const Triangle &p_first, const Triangle &p_second,
                                                const MeshQualityOptions &p_options = {});
} // namespace cpgeo::utils
