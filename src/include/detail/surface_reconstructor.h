#pragma once

#include "../types/symmetric_mesh.h"
#include "surface_builder.h"
#include "surface_mapper.h"
#include "../types/surface_state.h"
#include "../half_edge_mesh.h"
#include "../types/sphere_frame.h"
#include "../types/coordinates.h"
#include "../types/reconstruction_options.h"
#include "../types/sampling_options.h"
#include "../types/mesh_quality_options.h"
#include "../types/triangle_mesh.h"

#include <cstddef>
#include <span>
#include <tuple>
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
        /// @param[in] p_fixed_control_indices Source control indices in desired seed order for reconstruction.
        ///     Supply these with the default reference mesh and a zero fixed seed count.
        /// @return An owned unit-sphere triangulation with the fixed seed prefix preserved.
        [[nodiscard]] TriangleMesh sample_reference_mesh(
            const SurfaceState &p_source, const SamplingOptions &p_options, std::span<const Point3> p_initial_nodes,
            std::size_t p_fixed_count, std::span<const Index> p_fixed_control_indices = {}) const;

        /// Maps the reference sampling mesh into physical space.
        ///
        /// @param[in] p_source Source surface supplying the geometry and mapping for this
        ///     operation.
        /// @param[in] p_options Target physical edge length and number of smoothing sweeps.
        /// @param[in] p_initial_nodes Ordered unit-sphere seeds. An empty span selects the
        ///     current reference nodes.
        /// @param[in] p_fixed_count Number of leading seeds whose reference coordinates and
        ///     indices are fixed.
        /// @param[in] p_fixed_control_indices Source control indices in desired seed order for reconstruction.
        ///     Supply these with the default reference mesh and a zero fixed seed count.
        /// @return Physical vertices with the ordering and connectivity of
        ///     sample_reference_mesh for the same inputs.
        [[nodiscard]] TriangleMesh sample_mesh(
            const SurfaceState &p_source, const SamplingOptions &p_options, std::span<const Point3> p_initial_nodes,
            std::size_t p_fixed_count, std::span<const Index> p_fixed_control_indices = {}) const;

        /// Builds a replacement model while preserving the specified physical controls.
        ///
        /// @param[in] p_source Source surface supplying the geometry and mapping for this
        ///     operation.
        /// @param[in] p_options Sampling settings, control-fitting switch, and regularization
        ///     weight.
        /// @return Complete candidate, including its current fixed labels and group action.
        [[nodiscard]] SurfaceState reconstruct(const SurfaceState &p_source,
                                               const ReconstructionOptions &p_options) const;

    private:
        /// Stitches the sampled mesh and validates its fixed orbits and seam geometry.
        /// @param[in] p_source Original surface supplying the sample positions.
        /// @param[in] p_samples Physical mesh and its corresponding unit-sphere samples.
        /// @param[in] p_constraints Group and fixed prefix in sample numbering.
        /// @return Validated symmetric mesh and its orbit correspondence.
        [[nodiscard]] static SymmetricMesh apply_sample_symmetry(const SurfaceState &p_source, const SurfaceSnapshot &p_samples,
                                                                  const SymmetryGroup &p_constraints);

        /// Local spring problem. Movable vertices precede its read-only boundary.
        struct SmoothingPatch
        {
            std::vector<Index> m_vertex_indices;
            std::size_t m_active_count{};
            std::vector<std::array<Index, 2>> m_edges;
            std::vector<Triangle> m_faces;
            std::vector<Index> m_source_faces;
            double m_volume_budget6{};
        };

        /// Adapts a borrowed reference mesh in place, preserving edges between fixed controls.
        /// @param[in] p_state Source surface used to evaluate physical geometry.
        /// @param[in] p_options Target spacing and smoothing sweep count.
        /// @param[in,out] p_mesh Reference coordinates and half-edge topology edited in place.
        /// @param[in] p_fixed Number of protected leading reference vertices.
        /// @param[in] p_fixed_control_indices Source control indices in fixed seed order for reconstruction.
        ///     An empty span evaluates every seed on the source surface during sampling.
        void refine_reference_mesh(const SurfaceState &p_state, const SamplingOptions &p_options,
                                   TriangleMesh &p_mesh, std::size_t p_fixed,
                                   std::span<const Index> p_fixed_control_indices) const;

        using SeedEdge = std::tuple<double, Index, Index>; // Signed length priority and endpoints.
        enum class DensityChange { none, collapsed, split };

        /// Ranks admissible edge lengths for one density adjustment.
        static std::vector<SeedEdge> rank_seed_edges(const TriangleMesh &p_mesh, std::span<const Point3> p_positions,
                                                     double p_size, std::size_t p_fixed);
        /// Applies compatible, quality-improving edits and compacts the resulting reference mesh.
        /// @param[in] p_state Source surface for evaluating proposed reference midpoints.
        /// @param[in,out] p_mesh Reference vertices and closed connectivity.
        /// @param[in] p_candidates Short and long edges in processing order.
        /// @param[in] p_positions Existing physical samples including prescribed controls.
        /// @param[in] p_quality Physical length, angle and normal targets used by flips.
        /// @return Whether the accepted batch split edges, only collapsed edges, or made no edits.
        static DensityChange apply_seed_edits(const SurfaceState &p_state, TriangleMesh &p_mesh,
                                               std::span<const SeedEdge> p_candidates,
                                               std::vector<Point3> p_positions, const MeshQualityOptions &p_quality);

        /// Splits long edges and collapses short ones using their physical lengths.
        ///
        /// @param[in] p_source Source surface supplying the geometry and mapping for this
        ///     operation.
        /// @param[in,out] p_reference_mesh Borrowed unit-sphere seed mesh edited in place.
        /// @param[in] p_seed_size Target edge length measured on the physical surface in model
        ///     units.
        /// @param[in] p_fixed_count Number of leading seeds whose reference coordinates and
        ///     indices are fixed.
        /// @param[in] p_fixed_control_indices Source controls whose exact physical positions are used
        ///     for the leading reconstruction seeds. An empty span uses mapped sample positions.
        void adapt_seed_density(const SurfaceState &p_source, TriangleMesh &p_reference_mesh,
                                double p_seed_size, std::size_t p_fixed_count,
                                std::span<const Index> p_fixed_control_indices) const;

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
        /// @param[in] p_fixed_control_indices Source control indices in fixed seed order for reconstruction.
        ///     An empty span evaluates every seed on the source surface during sampling.
        /// @return Updated reference vertices in mesh order, subject to the 5% whole-sweep
        ///     volume limit.
        [[nodiscard]] std::vector<Point3> run_patch_sweep(const SurfaceState &p_source,
                                                          std::span<const SmoothingPatch> p_patches,
                                                          std::vector<Point3> p_reference_vertices,
                                                          std::span<const Index> p_fixed_control_indices) const;

        /// Optimizes one patch in local chart coordinates with Newton steps and backtracking.
        ///
        /// @param[in] p_source Source surface supplying the geometry and mapping for this
        ///     operation.
        /// @param[in] p_patch Movable seed indices, fixed neighborhood, edges, and volume
        ///     allowance for this patch.
        /// @param[in] p_local_vertices Unit-sphere vertices in patch order, with the movable
        ///     vertices first.
        /// @param[in] p_fixed_control_indices Source control indices in fixed seed order for reconstruction.
        ///     An empty span evaluates every seed on the source surface during sampling.
        /// @return Updated movable vertices in patch order for the producer to commit.
        [[nodiscard]] std::vector<Point3> smooth_patch(const SurfaceState &p_source, const SmoothingPatch &p_patch,
                                                       std::vector<Point3> p_local_vertices,
                                                       std::span<const Index> p_fixed_control_indices) const;

        /// Fits free control displacements by regularized least squares on the final topology.
        /// @param[in,out] p_candidate Candidate state receiving the fitted controls. Symmetric surfaces
        ///     apply the full fit to free primary controls and update their symmetry images.
        /// @param[in] p_fixed_targets Sampled targets for fixed rows of the ordinary fit.
        ///     Symmetric fits use the initial primary positions as targets for all query rows.
        /// @param[in] p_matching_alpha Nonnegative displacement regularization.
        void fit_control_points(SurfaceState &p_candidate, std::span<const Point3> p_fixed_targets,
                                double p_matching_alpha) const;

        /// Chooses a local stereographic frame for a patch solve.
        ///
        /// @param[in] p_movable_vertices Unit-sphere vertices that the patch optimizer may move.
        /// @return An orthonormal frame with its pole away from the movable vertices.
        [[nodiscard]] static SphereFrame choose_patch_frame(std::span<const Point3> p_movable_vertices);

        /// Normalizes an axis for the smoothing stereographic chart.
        /// @param[in] p_direction Owned nonzero reference-space axis.
        /// @return Unit direction computed with the Euclidean norm.
        [[nodiscard]] static Point3 normalize_chart_axis(Point3 p_direction);

        const SurfaceBuilder &m_builder;
        const SurfaceMapper &m_mapper;
    };
} // namespace cpgeo::detail
