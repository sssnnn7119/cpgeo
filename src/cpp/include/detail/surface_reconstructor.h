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
        /// @param[in] builder Borrowed construction component. Its lifetime must cover this
        ///     reconstructor.
        /// @param[in] mapper Borrowed mapping component. Its lifetime must cover this
        ///     reconstructor.
        SurfaceReconstructor(const SurfaceBuilder &builder, const SurfaceMapper &mapper);

        /// Samples the surface on its reference sphere.
        ///
        /// @param[in] source Source surface supplying the geometry and mapping for this
        ///     operation.
        /// @param[in] options Target physical edge length and number of smoothing sweeps.
        /// @param[in] initial_nodes Ordered unit-sphere seeds. An empty span selects the
        ///     current reference nodes.
        /// @param[in] fixed_count Number of leading seeds whose reference coordinates and
        ///     indices are fixed.
        /// @return An owned unit-sphere triangulation with the fixed seed prefix preserved.
        [[nodiscard]] TriangleMesh sample_reference_mesh(const SurfaceState &source,
                                                         const SamplingOptions &options, std::span<const Point3> initial_nodes, std::size_t fixed_count) const;

        /// Maps the reference sampling mesh into physical space.
        ///
        /// @param[in] source Source surface supplying the geometry and mapping for this
        ///     operation.
        /// @param[in] options Target physical edge length and number of smoothing sweeps.
        /// @param[in] initial_nodes Ordered unit-sphere seeds. An empty span selects the
        ///     current reference nodes.
        /// @param[in] fixed_count Number of leading seeds whose reference coordinates and
        ///     indices are fixed.
        /// @return Physical vertices with the ordering and connectivity of
        ///     sample_reference_mesh for the same inputs.
        [[nodiscard]] TriangleMesh sample_mesh(const SurfaceState &source,
                                               const SamplingOptions &options, std::span<const Point3> initial_nodes, std::size_t fixed_count) const;

        /// Approximates the surface with bicubic patches within the sampled position tolerance.
        ///
        /// @param[in] source Source surface supplying the geometry and mapping for this
        ///     operation.
        /// @param[in] options Position tolerance in model units, span limit, and target node
        ///     count per patch.
        /// @return Patches, chart information, and sampled position and seam errors.
        [[nodiscard]] SplineFit fit_spline_patches(const SurfaceState &source, const FitOptions &options) const;

        /// Builds a replacement model while preserving the specified physical controls.
        ///
        /// @param[in] source Source surface supplying the geometry and mapping for this
        ///     operation.
        /// @param[in] options Sampling settings, control-fitting switch, and regularization
        ///     weight.
        /// @param[in] fixed_control_indices Current indices of controls to retain at their
        ///     exact physical positions.
        /// @return The candidate state and the new fixed-control indices in input order.
        [[nodiscard]] Reconstruction reconstruct(const SurfaceState &source,
                                                 const ReconstructionOptions &options, std::span<const Index> fixed_control_indices) const;

    private:
        /// Adapt an already triangulated reference mesh, preserving edges between fixed controls.
        [[nodiscard]] TriangleMesh refine_reference_mesh(const SurfaceState &state, const SamplingOptions &options,
                                                         TriangleMesh mesh, std::size_t fixed) const;

        /// Splits long edges and collapses short ones using their physical lengths.
        ///
        /// @param[in] source Source surface supplying the geometry and mapping for this
        ///     operation.
        /// @param[in] reference_mesh Triangulated seed mesh in unit-sphere coordinates.
        /// @param[in] seed_size Target edge length measured on the physical surface in model
        ///     units.
        /// @param[in] fixed_count Number of leading seeds whose reference coordinates and
        ///     indices are fixed.
        /// @return The updated reference mesh with its fixed seed prefix intact.
        [[nodiscard]] TriangleMesh adapt_seed_density(const SurfaceState &source, TriangleMesh reference_mesh,
                                                      double seed_size, std::size_t fixed_count) const;

        /// Partitions a sweep into overlapping patches and divides each shared face allowance
        /// among its patches.
        ///
        /// @param[in] reference_vertices Unit-sphere seed coordinates in topology vertex order.
        /// @param[in] topology Oriented triangle connectivity in the original vertex and face order.
        /// @param[in] fixed_count Number of leading seeds whose reference coordinates and
        ///     indices are fixed.
        /// @return Patches with movable vertices, read-only neighbors, and local volume
        ///     allowances.
        [[nodiscard]] static std::vector<SmoothingPatch> build_smoothing_patches(std::span<const Point3> reference_vertices,
                                                                                 const HalfEdgeMesh &topology, std::size_t fixed_count);

        /// Runs one smoothing sweep before edge flips. Independent patches share the thread
        /// budget, and conflicting patches commit in order.
        ///
        /// @param[in] source Source surface supplying the geometry and mapping for this
        ///     operation.
        /// @param[in] patches Ordered smoothing patches with their conflicts and volume
        ///     allowances.
        /// @param[in] reference_vertices Unit-sphere vertices in mesh order at sweep entry.
        /// @return Updated reference vertices in mesh order, subject to the 5% whole-sweep
        ///     volume limit.
        [[nodiscard]] std::vector<Point3> run_patch_sweep(const SurfaceState &source,
                                                          std::span<const SmoothingPatch> patches, std::vector<Point3> reference_vertices) const;

        /// Optimizes one patch in local chart coordinates with Newton steps and backtracking.
        ///
        /// @param[in] source Source surface supplying the geometry and mapping for this
        ///     operation.
        /// @param[in] patch Movable seed indices, fixed neighborhood, edges, and volume
        ///     allowance for this patch.
        /// @param[in] local_vertices Unit-sphere vertices in patch order, with the movable
        ///     vertices first.
        /// @return Updated movable vertices in patch order for the producer to commit.
        [[nodiscard]] std::vector<Point3> smooth_patch(const SurfaceState &source, const SmoothingPatch &patch,
                                                       std::vector<Point3> local_vertices) const;

        /// Fits candidate control positions to physical targets by regularized least squares.
        ///
        /// @param[in] candidate Candidate state supplying the basis for the fitted controls.
        /// @param[in] targets Physical positions sampled from the source surface in fitting-row
        ///     order.
        /// @param[in] fixed_positions Exact physical positions prescribed for the leading
        ///     candidate controls.
        /// @param[in] matching_alpha Nonnegative regularization weight. Zero selects ordinary
        ///     least squares.
        /// @return Physical control positions in candidate order with fixed_positions preserved
        ///     exactly.
        [[nodiscard]] std::vector<Point3> fit_control_points(const SurfaceState &candidate,
                                                             std::span<const Point3> targets, std::span<const Point3> fixed_positions, double matching_alpha) const;

        /// Partitions the reference domain according to the requested control-node count.
        ///
        /// @param[in] source Source surface supplying the geometry and mapping for this
        ///     operation.
        /// @param[in] chart Optional axial parameterization. An empty value selects the
        ///     standard cube-sphere chart.
        /// @param[in] options Position tolerance in model units, span limit, and target node
        ///     count per patch.
        /// @return Tiles with root faces, UV bounds, and assigned reference nodes.
        [[nodiscard]] std::vector<SplineTile> partition_spline_tiles(const SurfaceState &source,
                                                                     const std::optional<AxialChart> &chart, const FitOptions &options) const;

        /// Fits adjacent tiles with shared boundaries and refines them within the configured
        /// span limit.
        ///
        /// @param[in] source Source surface supplying the geometry and mapping for this
        ///     operation.
        /// @param[in] tiles Reference-domain tiles to fit, with their bounds and assigned
        ///     nodes.
        /// @param[in] chart Optional axial parameterization. An empty value selects the
        ///     standard cube-sphere chart.
        /// @param[in] options Position tolerance in model units, span limit, and target node
        ///     count per patch.
        /// @return Bicubic patches and errors measured on independent validation samples.
        [[nodiscard]] SplineFit fit_spline_tiles(const SurfaceState &source, std::vector<SplineTile> tiles,
                                                 const std::optional<AxialChart> &chart, const FitOptions &options) const;

        const SurfaceBuilder &builder_;
        const SurfaceMapper &mapper_;
    };
} // namespace cpgeo::detail
