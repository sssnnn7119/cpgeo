#pragma once

#include "../half_edge_mesh.h"
#include "../types/coordinates.h"
#include "../types/mesh_quality_options.h"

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
    /// @return An owned counterclockwise half-edge mesh indexing the input sites.
    [[nodiscard]] HalfEdgeMesh triangulate_delaunay(std::span<const Point2> p_points);

    /// Builds closed triangle connectivity for distinct unit-sphere sites.
    ///
    /// @param[in] p_reference_points Unit-sphere sites in the index order used by the returned
    ///     faces.
    /// @return An owned outward-oriented half-edge mesh using every original site index.
    [[nodiscard]] HalfEdgeMesh triangulate_unit_sphere(std::span<const Point3> p_reference_points);

    /// Scores an interior diagonal against its alternative, including adjacent faces and reference winding.
    [[nodiscard]] bool improves_edge_flip(std::span<const Point3> p_positions, const HalfEdgeMesh &p_mesh,
                                          Index p_edge, std::span<const Point3> p_reference_points,
                                          const MeshQualityOptions &p_quality);

    /// Improves triangle quality by flipping interior edges.
    ///
    /// @param[in] p_vertices Vertex positions used to assess triangle quality.
    /// @param[in,out] p_topology Borrowed oriented half-edge mesh modified in place.
    /// @param[in] p_max_iterations Maximum number of edge-flip iterations.
    /// @param[in] p_reference_points Optional unit-sphere positions with the same vertex indices,
    ///     used to guard face winding.
    /// @param[in] p_fixed_count Protect edges joining vertices in this leading prefix.
    /// @param[in] p_copy_vertex_count With copy-major symmetry numbering, keep flips within cross-copy faces.
    /// @param[in] p_quality Shared soft costs for angles, adjacent normals and target spacing.
    void optimize_edge_flips(std::span<const Point3> p_vertices,
                                                   HalfEdgeMesh &p_topology, std::size_t p_max_iterations,
                                                   std::span<const Point3> p_reference_points = {},
                                                   std::size_t p_fixed_count = 0,
                                                   const MeshQualityOptions &p_quality = {}, std::size_t p_copy_vertex_count = 0);
} // namespace cpgeo::utils
