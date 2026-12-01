#pragma once

#include "../half_edge_mesh.h"
#include "../types/coordinates.h"

#include <cstddef>
#include <span>
#include <vector>

namespace cpgeo::utils
{
    /// Evaluates a planar orientation determinant with double-precision FMA compensation.
    /// @param[in] p_first_point First planar triangle corner.
    /// @param[in] p_second_point Second planar triangle corner.
    /// @param[in] p_third_point Third planar triangle corner.
    /// @return Twice the signed area, rounded to double precision.
    [[nodiscard]] double planar_determinant(Point2 p_first_point, Point2 p_second_point,
                                             Point2 p_third_point);

    /// Computes a planar Delaunay triangulation.
    ///
    /// @param[in] p_points Planar sites in the index order used by the returned faces.
    /// @return Counterclockwise triangles indexing the input sites.
    [[nodiscard]] std::vector<Triangle> triangulate_delaunay(std::span<const Point2> p_points);

    /// Builds closed triangle connectivity for distinct unit-sphere sites.
    ///
    /// @param[in] p_reference_points Unit-sphere sites in the index order used by the returned
    ///     faces.
    /// @return Outward-oriented triangles that use every site at its original input index.
    [[nodiscard]] std::vector<Triangle> triangulate_unit_sphere(std::span<const Point3> p_reference_points);

    /// Improves triangle quality by flipping interior edges.
    ///
    /// @param[in] p_vertices Vertex positions used to assess triangle quality.
    /// @param[in] p_topology Owned oriented half-edge mesh used for local diagonal flips.
    /// @param[in] p_max_iterations Maximum number of edge-flip iterations.
    /// @param[in] p_reference_points Optional unit-sphere positions with the same vertex indices,
    ///     used to guard face winding.
    /// @param[in] p_fixed_count Protect edges joining vertices in this leading prefix.
    /// @return Updated connectivity using the original vertex indices.
    [[nodiscard]] HalfEdgeMesh optimize_edge_flips(std::span<const Point3> p_vertices,
                                                   HalfEdgeMesh p_topology, std::size_t p_max_iterations,
                                                   std::span<const Point3> p_reference_points = {},
                                                   std::size_t p_fixed_count = 0);
} // namespace cpgeo::utils
