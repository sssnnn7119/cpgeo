#pragma once

#include "../types/reconstruction.h"
#include "../types/smoothing_patch.h"
#include "../types/spline_tile.h"
#include "surface_builder.h"
#include "surface_mapper.h"
#include "../types/surface_state.h"
#include "../half_edge_mesh.h"
#include "../types/axial_chart.h"
#include "../types/coordinates.h"
#include "../types/fit_options.h"
#include "../types/reconstruction_options.h"
#include "../types/sampling_options.h"
#include "../types/spline_fit.h"
#include "../types/triangle_mesh.h"

#include <cstddef>
#include <optional>
#include <span>
#include <vector>

namespace cpgeo::detail
{
    class SurfaceReconstructor
    {
    public:
        /// Borrows builder and mapper for sampling and rebuilding. Both components must outlive
        /// this reconstructor.
        ///
        /// @param[in] p_builder Borrowed construction component. Its lifetime must cover this
        ///     reconstructor.
        /// @param[in] p_mapper Borrowed mapping component. Its lifetime must cover this
        ///     reconstructor.
        SurfaceReconstructor(const SurfaceBuilder &p_builder, const SurfaceMapper &p_mapper);

        /// Samples the surface on its reference sphere.
        ///
        /// @param[in] p_source Source surface supplying the geometry and mapping for this
        ///     operation.
        /// @param[in] p_options Target physical edge length and number of smoothing sweeps.
        /// @param[in] p_initial_nodes Ordered unit-sphere seeds. An empty span selects the
        ///     current reference nodes.
        /// @param[in] p_fixed_count Number of leading seeds whose reference coordinates and
        ///     indices are fixed.
        /// @return An owned unit-sphere triangulation with the fixed seed prefix preserved.
        [[nodiscard]] TriangleMesh sample_reference_mesh(const SurfaceState &p_source,
                                                         const SamplingOptions &p_options, std::span<const Point3> p_initial_nodes, std::size_t p_fixed_count) const;

        /// Maps the reference sampling mesh into physical space.
        ///
        /// @param[in] p_source Source surface supplying the geometry and mapping for this
        ///     operation.
        /// @param[in] p_options Target physical edge length and number of smoothing sweeps.
        /// @param[in] p_initial_nodes Ordered unit-sphere seeds. An empty span selects the
        ///     current reference nodes.
        /// @param[in] p_fixed_count Number of leading seeds whose reference coordinates and
        ///     indices are fixed.
        /// @return Physical vertices with the ordering and connectivity of
        ///     sample_reference_mesh for the same inputs.
        [[nodiscard]] TriangleMesh sample_mesh(const SurfaceState &p_source,
                                               const SamplingOptions &p_options, std::span<const Point3> p_initial_nodes, std::size_t p_fixed_count) const;

        /// Approximates the surface with bicubic patches within the sampled position tolerance.
        ///
        /// @param[in] p_source Source surface supplying the geometry and mapping for this
        ///     operation.
        /// @param[in] p_options Position tolerance in model units, span limit, and target node
        ///     count per patch.
        /// @return Patches, chart information, and sampled position and seam errors.
        [[nodiscard]] SplineFit fit_spline_patches(const SurfaceState &p_source, const FitOptions &p_options) const;

        /// Builds a replacement model while preserving the specified physical controls.
        ///
        /// @param[in] p_source Source surface supplying the geometry and mapping for this
        ///     operation.
        /// @param[in] p_options Sampling settings, control-fitting switch, and regularization
        ///     weight.
        /// @param[in] p_fixed_control_indices Current indices of controls to retain at their
        ///     exact physical positions.
        /// @return The candidate state and the new fixed-control indices in input order.
        [[nodiscard]] Reconstruction reconstruct(const SurfaceState &p_source,
                                                 const ReconstructionOptions &p_options, std::span<const Index> p_fixed_control_indices) const;

    private:
        /// Adapt an already triangulated reference mesh, preserving edges between fixed controls.
        [[nodiscard]] TriangleMesh refine_reference_mesh(const SurfaceState &p_state, const SamplingOptions &p_options,
                                                         TriangleMesh p_mesh, std::size_t p_fixed) const;

        /// Splits long edges and collapses short ones using their physical lengths.
        ///
        /// @param[in] p_source Source surface supplying the geometry and mapping for this
        ///     operation.
        /// @param[in] p_reference_mesh Triangulated seed mesh in unit-sphere coordinates.
        /// @param[in] p_seed_size Target edge length measured on the physical surface in model
        ///     units.
        /// @param[in] p_fixed_count Number of leading seeds whose reference coordinates and
        ///     indices are fixed.
        /// @return The updated reference mesh with its fixed seed prefix intact.
        [[nodiscard]] TriangleMesh adapt_seed_density(const SurfaceState &p_source, TriangleMesh p_reference_mesh,
                                                      double p_seed_size, std::size_t p_fixed_count) const;

        /// Partitions a sweep into overlapping patches and divides each shared face allowance
        /// among its patches.
        ///
        /// @param[in] p_reference_vertices Unit-sphere seed coordinates in topology vertex order.
        /// @param[in] p_topology Oriented triangle connectivity in the original vertex and face order.
        /// @param[in] p_fixed_count Number of leading seeds whose reference coordinates and
        ///     indices are fixed.
        /// @return Patches with movable vertices, read-only neighbors, and local volume
        ///     allowances.
        [[nodiscard]] static std::vector<SmoothingPatch> build_smoothing_patches(std::span<const Point3> p_reference_vertices,
                                                                                 const HalfEdgeMesh &p_topology, std::size_t p_fixed_count);

        /// Runs one smoothing sweep before edge flips. Independent patches share the thread
        /// budget, and conflicting patches commit in order.
        ///
        /// @param[in] p_source Source surface supplying the geometry and mapping for this
        ///     operation.
        /// @param[in] p_patches Ordered smoothing patches with their conflicts and volume
        ///     allowances.
        /// @param[in] p_reference_vertices Unit-sphere vertices in mesh order at sweep entry.
        /// @return Updated reference vertices in mesh order, subject to the 5% whole-sweep
        ///     volume limit.
        [[nodiscard]] std::vector<Point3> run_patch_sweep(const SurfaceState &p_source,
                                                          std::span<const SmoothingPatch> p_patches, std::vector<Point3> p_reference_vertices) const;

        /// Optimizes one patch in local chart coordinates with Newton steps and backtracking.
        ///
        /// @param[in] p_source Source surface supplying the geometry and mapping for this
        ///     operation.
        /// @param[in] p_patch Movable seed indices, fixed neighborhood, edges, and volume
        ///     allowance for this patch.
        /// @param[in] p_local_vertices Unit-sphere vertices in patch order, with the movable
        ///     vertices first.
        /// @return Updated movable vertices in patch order for the producer to commit.
        [[nodiscard]] std::vector<Point3> smooth_patch(const SurfaceState &p_source, const SmoothingPatch &p_patch,
                                                       std::vector<Point3> p_local_vertices) const;

        /// Fits candidate control positions to physical targets by regularized least squares.
        ///
        /// @param[in] p_candidate Candidate state supplying the basis for the fitted controls.
        /// @param[in] p_targets Physical positions sampled from the source surface in fitting-row
        ///     order.
        /// @param[in] p_fixed_positions Exact physical positions prescribed for the leading
        ///     candidate controls.
        /// @param[in] p_matching_alpha Nonnegative regularization weight. Zero selects ordinary
        ///     least squares.
        /// @return Physical control positions in candidate order with fixed_positions preserved
        ///     exactly.
        [[nodiscard]] std::vector<Point3> fit_control_points(const SurfaceState &p_candidate,
                                                             std::span<const Point3> p_targets, std::span<const Point3> p_fixed_positions, double p_matching_alpha) const;

        /// Partitions the reference domain according to the requested control-node count.
        ///
        /// @param[in] p_source Source surface supplying the geometry and mapping for this
        ///     operation.
        /// @param[in] p_chart Optional axial parameterization. An empty value selects the
        ///     standard cube-sphere chart.
        /// @param[in] p_options Position tolerance in model units, span limit, and target node
        ///     count per patch.
        /// @return Tiles with root faces, UV bounds, and assigned reference nodes.
        [[nodiscard]] std::vector<SplineTile> partition_spline_tiles(const SurfaceState &p_source,
                                                                     const std::optional<AxialChart> &p_chart, const FitOptions &p_options) const;

        /// Fits adjacent tiles with shared boundaries and refines them within the configured
        /// span limit.
        ///
        /// @param[in] p_source Source surface supplying the geometry and mapping for this
        ///     operation.
        /// @param[in] p_tiles Reference-domain tiles to fit, with their bounds and assigned
        ///     nodes.
        /// @param[in] p_chart Optional axial parameterization. An empty value selects the
        ///     standard cube-sphere chart.
        /// @param[in] p_options Position tolerance in model units, span limit, and target node
        ///     count per patch.
        /// @return Bicubic patches and errors measured on independent validation samples.
        [[nodiscard]] SplineFit fit_spline_tiles(const SurfaceState &p_source, std::vector<SplineTile> p_tiles,
                                                 const std::optional<AxialChart> &p_chart, const FitOptions &p_options) const;

        const SurfaceBuilder &m_builder;
        const SurfaceMapper &m_mapper;
    };
} // namespace cpgeo::detail
