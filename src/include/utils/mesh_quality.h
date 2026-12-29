#pragma once

#include "../types/coordinates.h"
#include "../types/mesh_quality_options.h"
#include "../types/symmetry_group.h"

#include <map>
#include <span>
#include <utility>

namespace cpgeo::utils
{
    /// Converts the model angle targets to radians and cosine for one physical spacing.
    /// @param[in] p_constraints Stored angular preferences.
    /// @param[in] p_spacing Target physical edge length for this operation.
    /// @return Common options for topology edits and seam search.
    [[nodiscard]] MeshQualityOptions mesh_quality_options(const SymmetryGroup &p_constraints, double p_spacing);

    /// Subtracts physical positions or vectors.
    /// @param[in] p_first_point Minuend.
    /// @param[in] p_second_point Subtrahend.
    /// @return Component-wise difference.
    [[nodiscard]] Point3 difference(const Point3 &p_first_point, const Point3 &p_second_point);

    /// Computes a Euclidean scalar product.
    /// @param[in] p_first_point First vector.
    /// @param[in] p_second_point Second vector.
    /// @return Sum of the component products.
    [[nodiscard]] double dot_product(const Point3 &p_first_point, const Point3 &p_second_point);

    /// Measures a physical vector.
    /// @param[in] p_vector_components Vector components.
    /// @return Euclidean length.
    [[nodiscard]] double length(const Point3 &p_vector_components);

    /// Computes a three-dimensional cross product.
    /// @param[in] p_left Left operand.
    /// @param[in] p_right Right operand.
    /// @return Oriented product vector.
    [[nodiscard]] Point3 cross_product(const Point3 p_left, const Point3 p_right);

    /// Tests intersections away from a shared topological vertex or edge.
    /// @param[in] p_points Physical control coordinates.
    /// @param[in] p_first First oriented triangle.
    /// @param[in] p_second Second oriented triangle.
    /// @return Whether their interiors overlap beyond a shared simplex, within geometric tolerance.
    [[nodiscard]] bool intersecting_interiors(std::span<const Point3> p_points, const Triangle &p_first,
                                const Triangle &p_second);

    /// Measures a physical triangle's axis-aligned bounds.
    /// @param[in] p_points Physical vertices.
    /// @param[in] p_triangle Triangle vertex indices.
    /// @return Minimum X/Y/Z followed by maximum X/Y/Z.
    [[nodiscard]] std::array<double, 6> triangle_bounds(std::span<const Point3> p_points, const Triangle &p_triangle);

    /// Tests whether two physical face boxes are disjoint.
    /// @param[in] p_first First box.
    /// @param[in] p_second Second box.
    /// @return Whether one coordinate axis separates the boxes.
    [[nodiscard]] bool separated_bounds(const std::array<double, 6> &p_first, const std::array<double, 6> &p_second);

    /// Measures the smallest physical triangle angle using a scale-normalized area determinant.
    /// @param[in] p_vertices Physical positions indexed by the triangle.
    /// @param[in] p_triangle Oriented triangle with valid vertex indices.
    /// @return Minimum angle in radians, or zero for a degenerate triangle.
    [[nodiscard]] double triangle_minimum_angle(std::span<const Point3> p_vertices,
                                                const Triangle &p_triangle);

    /// Scores a face by inverse squared minimum angle, preferred-angle deficit and relative edge lengths.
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

    /// Scores a trial patch with each internal and external normal term counted once.
    /// @param[in] p_positions Physical points including proposed vertices.
    /// @param[in] p_faces Proposed triangles in physical vertex numbering.
    /// @param[in] p_existing Borrowed faces around the patch.
    /// @param[in] p_boundary Undirected edges mapped to adjacent existing face slots.
    /// @param[in] p_quality Common length, shape and normal targets.
    /// @return Mean cost per face, or infinity for an empty patch or degenerate face.
    [[nodiscard]] double patch_quality_cost(std::span<const Point3> p_positions, std::span<const Triangle> p_faces,
                                            std::span<const Triangle> p_existing,
                                            const std::map<std::pair<Index, Index>, Index> &p_boundary,
                                            const MeshQualityOptions &p_quality);
} // namespace cpgeo::utils
