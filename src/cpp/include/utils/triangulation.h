#pragma once

#include "../half_edge_mesh.h"
#include "../types/coordinates.h"

#include <cstddef>
#include <span>
#include <vector>

namespace cpgeo::utils
{
    /// Computes a planar Delaunay triangulation.
    ///
    /// @param[in] points Planar sites in the index order used by the returned faces.
    /// @return Counterclockwise triangles indexing the input sites.
    [[nodiscard]] std::vector<Triangle> triangulate_delaunay(std::span<const Point2> points);

    /// Builds closed triangle connectivity for distinct unit-sphere sites.
    ///
    /// @param[in] reference_points Unit-sphere sites in the index order used by the returned
    ///     faces.
    /// @return Outward-oriented triangles that use every site at its original input index.
    [[nodiscard]] std::vector<Triangle> triangulate_unit_sphere(std::span<const Point3> reference_points);

    /// Improves triangle quality by flipping interior edges.
    ///
    /// @param[in] vertices Vertex positions used to assess triangle quality.
    /// @param[in] topology Owned oriented half-edge mesh used for local diagonal flips.
    /// @param[in] max_iterations Maximum number of edge-flip iterations.
    /// @param[in] reference_points Optional unit-sphere positions with the same vertex indices,
    ///     used to guard face winding.
    /// @param[in] fixed_count Protect edges joining vertices in this leading prefix.
    /// @return Updated connectivity using the original vertex indices.
    [[nodiscard]] HalfEdgeMesh optimize_edge_flips(std::span<const Point3> vertices, HalfEdgeMesh topology,
                                                   std::size_t max_iterations, std::span<const Point3> reference_points = {},
                                                   std::size_t fixed_count = 0);
} // namespace cpgeo::utils
