#pragma once

#include "../types/surface_state.h"
#include "../types/sphere_frame.h"
#include "../half_edge_mesh.h"
#include "../types/coordinates.h"
#include "../types/surface_options.h"
#include "../types/symmetry_map.h"
#include "../types/triangle_mesh.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace cpgeo::detail
{
    class SurfaceBuilder
    {
      public:
        /// Parameterizes the control mesh, preserving its control-point indices and consistent
        /// physical winding.
        ///
        /// @param[in] p_control_mesh Closed genus-zero control mesh in physical space, with faces
        ///     indexing its vertices.
        /// @param[in] p_options Control influence count.
        /// @param[in] p_correspondence Symmetry groups indexed into p_control_mesh. An empty map
        ///     represents an ordinary build.
        /// @return An owned surface state with oriented knots, connectivity, support index, and
        ///     symmetry map.
        [[nodiscard]] SurfaceState build(TriangleMesh p_control_mesh, const SurfaceOptions &p_options,
                                         SymmetryMap p_correspondence = {}, std::vector<Point3> p_reference = {}) const;

      private:
        /// Near-half disk membership and its ordered common boundary.
        struct DiskCut
        {
            std::vector<std::uint8_t> m_inside;
            std::vector<Index> m_boundary; // Ordered vertices of the common loop.
        };

        /// Validates physical coordinates, influence count and closed mesh connectivity.
        static void validate_control_mesh(const TriangleMesh &p_mesh, std::size_t p_influence_count);
        /// Restores stored unit-sphere knots after checking coverage and orientation.
        static std::vector<Point3> restore_reference_nodes(std::vector<Point3> p_reference, const HalfEdgeMesh &p_topology);

        /// Parameterizes the topology using overlapping disks and six axial planar spring solves.
        ///
        /// @param[in] p_topology Oriented triangle connectivity in the original vertex and face order.
        /// @return One oriented unit-sphere knot per control point; the borrowed topology remains unchanged.
        [[nodiscard]] static std::vector<Point3> initialize_knots(const HalfEdgeMesh &p_topology);

        /// Finds a near-half disk cut with one common boundary loop.
        ///
        /// @param[in] p_topology Oriented triangle connectivity in the original vertex and face order.
        /// @param[in] p_seed Source vertex for the graph-distance partition.
        /// @return Disk membership and an ordered boundary, or an empty optional if no suitable
        ///     cut exists.
        [[nodiscard]] static std::optional<DiskCut> split_into_disks(const HalfEdgeMesh &p_topology, Index p_seed);

        /// Embeds the larger disk on a circle and transfers its inner anchors to the opposite chart.
        ///
        /// @param[in] p_cut Disk membership and ordered boundary shared by the two charts.
        /// @param[in] p_topology Oriented triangle connectivity in the original vertex and face order.
        /// @return Unit-sphere knots in control-point order.
        [[nodiscard]] static std::vector<Point3> embed_overlapping_charts(const DiskCut &p_cut,
                                                                          const HalfEdgeMesh &p_topology);

        /// Constructs the fallback embedding from a polar disk.
        ///
        /// @param[in] p_topology Oriented triangle connectivity in the original vertex and face order.
        /// @return Unit-sphere knots in control-point order.
        [[nodiscard]] static std::vector<Point3> embed_polar_disk(const HalfEdgeMesh &p_topology);

        /// Solves the planar edge springs for the free UV coordinates.
        ///
        /// @param[in] p_topology Oriented triangle connectivity in the original vertex and face order.
        /// @param[in] p_free_vertices Mask in vertex order. A nonzero entry selects a free chart
        ///     coordinate pair.
        /// @param[in] p_initial_uv Starting chart coordinates for all vertices, including the
        ///     fixed boundary.
        /// @return UV coordinates in vertex order, preserving the fixed entries of initial_uv.
        [[nodiscard]] static std::vector<Point2> solve_chart_springs(
            const HalfEdgeMesh &p_topology, std::span<const std::uint8_t> p_free_vertices,
            std::vector<Point2> p_initial_uv);

        /// Checks single coverage and reconciles reference orientation with physical winding.
        ///
        /// @param[in] p_knots Unit-sphere knots in control-point order.
        /// @param[in] p_topology Borrowed original half-edge connectivity.
        /// @return Oriented knots, or an empty optional if the coverage check fails.
        ///     A global chart reversal reflects the knots.
        [[nodiscard]] static std::optional<std::vector<Point3>> orient_reference_mesh(
            std::vector<Point3> p_knots, const HalfEdgeMesh &p_topology, bool p_allow_reflection = true);

        /// Solves the innermost 60% of a chart and dilates its enclosing disk to 60% spherical area.
        /// @param[in,out] p_nodes Unit-sphere knots in control order.
        /// @param[in] p_topology Spring connectivity.
        /// @param[in] p_frame Chart axes and stereographic projection pole.
        /// @return True after publishing the lifted chart.
        [[nodiscard]] static bool relax_spherical_cap(std::vector<Point3> &p_nodes, const HalfEdgeMesh &p_topology,
                                                      const SphereFrame &p_frame);

        /// Sweeps the six signed charts of the initial two-disk embedding.
        /// @param[in] p_uv Coordinates of the second Z chart after the disk solves.
        /// @param[in] p_topology Original control connectivity.
        /// @return Oriented reference nodes in control-point order.
        [[nodiscard]] static std::vector<Point3> relax_axial_charts(std::vector<Point2> p_uv,
                                                                    const HalfEdgeMesh &p_topology);

        /// Centers the median latitude of each axis with a hemisphere outside the 45–55% count band.
        [[nodiscard]] static std::vector<Point3> balance_hemispheres(std::vector<Point3> p_nodes,
                                                                     const HalfEdgeMesh &p_topology);

        /// Computes support radii from neighboring knots.
        ///
        /// @param[in] p_knots Unit-sphere knots in control-point order.
        /// @param[in] p_influence_count Neighbor rank, from 1 to the number of other knots.
        /// @return One chord distance per knot to its p_influence_count-th nearest other knot.
        [[nodiscard]] static std::vector<double> compute_support_thresholds(std::span<const Point3> p_knots,
                                                                            std::size_t p_influence_count);
    };
} // namespace cpgeo::detail
