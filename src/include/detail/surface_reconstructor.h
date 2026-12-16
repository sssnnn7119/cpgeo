#pragma once

#include "../types/symmetric_mesh.h"
#include "surface_builder.h"
#include "surface_mapper.h"
#include "../types/surface_state.h"
#include "../half_edge_mesh.h"
#include "../types/axial_chart.h"
#include "../types/sphere_frame.h"
#include "../types/coordinates.h"
#include "../types/fit_options.h"
#include "../types/reconstruction_options.h"
#include "../types/sampling_options.h"
#include "../types/spline_fit.h"
#include "../types/triangle_mesh.h"

#include <cstddef>
#include <optional>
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
        /// @return Complete candidate, including its current fixed labels and group action.
        [[nodiscard]] SurfaceState reconstruct(const SurfaceState &p_source,
                                               const ReconstructionOptions &p_options) const;

    private:
        /// Stitches the sampled mesh and validates its fixed orbits and seam geometry.
        static void apply_sample_symmetry(SymmetricMesh &p_controls, const SymmetryGroup &p_constraints);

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

        /// Rectangle on a cube face. Node coordinates use the root face's [0,1] chart.
        struct SplineTile
        {
            Index m_face{};
            std::array<double, 4> m_bounds{};
            std::vector<Point2> m_nodes;
        };

        /// Active cubic basis indices, values and first derivatives.
        struct CubicBasis
        {
            Index m_first;
            std::array<double,4> m_value;
            std::array<double,4> m_derivative;
        };

        /// Physical patch position and its two local tangent vectors.
        struct PatchEvaluation
        {
            Point3 m_position;
            Point3 m_tangent_u;
            Point3 m_tangent_v;
        };

        /// Unit normal and local UV of a validation sample on a patch boundary.
        struct SeamProbe
        {
            Point2 m_parameters;
            Point3 m_normal;
        };

        /// Position statistics, marked knot intervals and ordered boundary samples for one patch.
        struct SplineTileCheck
        {
            std::size_t m_sample_count{};
            double m_squared_error_sum{};
            double m_max_error{};
            std::array<std::vector<bool>, 2> m_split_intervals;
            std::vector<SeamProbe> m_seam_probes;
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
        /// Applies compatible collapses and splits and compacts the resulting reference mesh.
        static DensityChange apply_seed_edits(TriangleMesh &p_mesh, std::span<const SeedEdge> p_candidates);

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
        ///     move complete orbits and validate the stitched mesh before accepting a step.
        /// @param[in] p_fixed_targets Sampled targets for fixed rows of the ordinary fit.
        ///     Symmetric fits use the initial primary positions as targets for all query rows.
        /// @param[in] p_matching_alpha Nonnegative displacement regularization.
        void fit_control_points(SurfaceState &p_candidate, std::span<const Point3> p_fixed_targets,
                                double p_matching_alpha) const;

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

        /// Assigns identical poles to common patch edges and corners in partition order.
        /// @param[in] p_tiles Parameter domains in partition order.
        /// @param[in,out] p_patches Interpolated patches in the same order; replaces their boundary poles.
        static void share_spline_boundaries(std::span<const SplineTile> p_tiles, std::span<SplinePatch> p_patches);

        /// Checks a fitted patch after its shared boundary poles have been assigned.
        /// @param[in] p_state Original surface supplying physical target positions.
        /// @param[in] p_tile Parameter domain and source nodes assigned to this patch.
        /// @param[in] p_patch Bicubic patch with the round's common seam poles.
        /// @param[in] p_chart Reference sphere chart used for mapping cube coordinates.
        /// @param[in] p_tolerance Sampled position tolerance in model units.
        /// @return Local error statistics, refinement intervals, and ordered seam normals.
        [[nodiscard]] static SplineTileCheck check_spline_tile(const SurfaceState &p_state, const SplineTile &p_tile,
                                                               const SplinePatch &p_patch, const std::optional<AxialChart> &p_chart,
                                                               double p_tolerance);

        /// Embeds local patch parameters on the boundary of the chart cube.
        /// @param[in] p_tile Root face and its parameter bounds.
        /// @param[in] p_parameters Local UV coordinates in the unit square.
        /// @return Cube coordinates shared by touching patches.
        [[nodiscard]] static Point3 tile_cube_site(const SplineTile &p_tile, const Point2 &p_parameters);

        /// Chooses a local stereographic frame for a patch solve.
        ///
        /// @param[in] p_movable_vertices Unit-sphere vertices that the patch optimizer may move.
        /// @return An orthonormal frame with its pole away from the movable vertices.
        [[nodiscard]] static SphereFrame choose_patch_frame(std::span<const Point3> p_movable_vertices);

        /// Normalizes an axis for the smoothing stereographic chart.
        /// @param[in] p_direction Owned nonzero reference-space axis.
        /// @return Unit direction computed with the Euclidean norm.
        [[nodiscard]] static Point3 normalize_chart_axis(Point3 p_direction);

        /// Splits all intersecting spline tiles along a common cube coordinate.
        /// @param[in] p_tiles Owned conforming tile partition.
        /// @param[in] p_axis Cube coordinate axis.
        /// @param[in] p_split_coordinate Root-coordinate position in [0,1].
        /// @return Updated partition with each node assigned to one child.
        [[nodiscard]] static std::vector<SplineTile> split_strip(std::vector<SplineTile> p_tiles,
                                                                 int p_axis, double p_split_coordinate);

        /// Selects a logarithmic axial chart for two concentrated groups of reference knots.
        /// @param[in] p_geometry Reference nodes and their support radii.
        /// @return An axial chart for elongated parameterizations, or the standard cube chart.
        [[nodiscard]] static std::optional<AxialChart> select_axial_chart(const SurfaceSnapshot &p_geometry);
        /// Maps a sphere site to its cube face coordinates in [-1,1].
        /// @param[in] p_reference_point Reference-sphere site in world coordinates.
        /// @param[in] p_chart Axial chart or empty for the cube-sphere chart.
        /// @return Cube coordinates on the boundary of [-1,1]^3.
        [[nodiscard]] static Point3 to_cube(const Point3 &p_reference_point, const std::optional<AxialChart> &p_chart);
        /// Maps cube coordinates in [-1,1] to a unit reference direction.
        /// @param[in] p_cube Site on the boundary of [-1,1]^3.
        /// @param[in] p_chart Axial chart or empty for the cube-sphere chart.
        /// @return Unit reference direction in world coordinates.
        [[nodiscard]] static Point3 from_cube(const Point3 &p_cube, const std::optional<AxialChart> &p_chart);
        /// Returns the two increasing coordinate axes that orient this cube face outward.
        /// @param[in] p_face Root face index in +X,-X,+Y,-Y,+Z,-Z order.
        /// @return Coordinate axes for increasing u and v.
        [[nodiscard]] static std::array<int, 2> face_axes(Index p_face);
        /// Embeds root-face parameters in the cube.
        /// @param[in] p_face Root face index.
        /// @param[in] p_u_parameter Root parameter in [0,1].
        /// @param[in] p_v_parameter Root parameter in [0,1].
        /// @return Cube coordinates in [-1,1].
        [[nodiscard]] static Point3 cube_site(Index p_face, double p_u_parameter, double p_v_parameter);
        /// Returns the Greville interpolation sites of a clamped cubic knot vector.
        /// @param[in] p_breaks Strictly increasing normalized knot breaks.
        /// @return One parameter per control point.
        [[nodiscard]] static std::vector<double> spline_sites(std::span<const double> p_breaks);
        /// Evaluates a bicubic patch using the four active basis functions on each axis.
        /// @param[in] p_patch Fitted patch with v poles stored contiguously.
        /// @param[in] p_u_basis Active u basis indices, values and derivatives.
        /// @param[in] p_v_basis Active v basis indices, values and derivatives.
        /// @param[in] p_tangents Include the two tangent vectors for a seam probe.
        /// @return Position and the requested tangents.
        [[nodiscard]] static PatchEvaluation evaluate_patch(const SplinePatch &p_patch, const CubicBasis &p_u_basis,
                                                            const CubicBasis &p_v_basis, bool p_tangents);

        /// Computes the scalar product used by axial spline charts.
        /// @param[in] p_first_vector First reference-space vector.
        /// @param[in] p_second_vector Second reference-space vector.
        /// @return Sum of component products in axis order.
        [[nodiscard]] static double spline_dot_product(const Point3 &p_first_vector,
                                                        const Point3 &p_second_vector);

        /// Normalizes a nonzero direction for an axial spline chart.
        /// @param[in] p_direction Owned reference-space direction.
        /// @return Direction divided by its Euclidean length.
        [[nodiscard]] static Point3 normalize_spline_direction(Point3 p_direction);

        /// Reads the full cubic knot vector from its distinct clamped breaks.
        /// @param[in] p_breaks Ordered distinct breaks including both endpoints once.
        /// @param[in] p_knot_index Index in the full clamped knot vector.
        /// @return Knot value with repeated endpoint multiplicity.
        [[nodiscard]] static double spline_knot(std::span<const double> p_breaks, int p_knot_index);

        /// Evaluates the four active cubic basis values and their first derivatives.
        /// @param[in] p_breaks Ordered distinct clamped breaks.
        /// @param[in] p_parameter Parameter on the normalized spline axis.
        /// @return First active basis index, values and first derivatives.
        [[nodiscard]] static CubicBasis evaluate_cubic_basis(std::span<const double> p_breaks,
                                                             double p_parameter);

        /// Solves the banded interpolation equations along one tensor-product axis.
        /// @param[in] p_breaks Ordered distinct clamped breaks on this axis.
        /// @param[in] p_values Owned physical sample grid in line/stride order.
        /// @param[in] p_stride Distance between consecutive sites of one line.
        /// @param[in] p_lines Number of interpolation lines sharing the same matrix.
        /// @return Owned grid after solving all lines in all three physical coordinates.
        [[nodiscard]] static std::vector<Point3> solve_spline_axis(std::span<const double> p_breaks,
                                                                   std::vector<Point3> p_values,
                                                                   int p_stride, int p_lines);

        const SurfaceBuilder &m_builder;
        const SurfaceMapper &m_mapper;
    };
} // namespace cpgeo::detail
