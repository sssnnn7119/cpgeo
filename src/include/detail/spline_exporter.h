#pragma once

#include "../types/fit_options.h"
#include "../types/spline_fit.h"
#include "../types/surface_state.h"

#include <filesystem>
#include <span>
#include <stdexcept>

namespace cpgeo::detail
{
    /// The target platform requires a Gmsh SDK for STEP export.
    class GmshUnavailable final : public std::runtime_error
    {
      public:
        using std::runtime_error::runtime_error;
    };

    /// Adaptive bicubic approximation and STEP solid construction.
    class SplineExporter
    {
      public:
        /// Approximates the surface with bicubic patches within the sampled position tolerance.
        ///
        /// @param[in] p_source Source surface supplying the geometry and mapping for this
        ///     operation.
        /// @param[in] p_options Position tolerance in model units, span limit, and target node
        ///     count per patch.
        /// @return Patches, chart information, and sampled position and seam errors.
        [[nodiscard]] static SplineFit fit(const SurfaceState &p_source, const FitOptions &p_options);

        /// Sew the fitted bicubic faces into a single solid and write it in millimetres.
        /// @param[in] p_patches Clamped bicubic control nets in [u][v] order.
        /// @param[in] p_path Destination for the complete STEP document.
        static void write_step(std::span<const SplinePatch> p_patches, const std::filesystem::path &p_path);

      private:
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
            std::array<double, 4> m_value;
            std::array<double, 4> m_derivative;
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

        /// Partitions the reference domain according to the requested control-node count.
        ///
        /// @param[in] p_source Source surface supplying the geometry and mapping for this
        ///     operation.
        /// @param[in] p_chart Optional axial parameterization. An empty value selects the
        ///     standard cube-sphere chart.
        /// @param[in] p_options Position tolerance in model units, span limit, and target node
        ///     count per patch.
        /// @return Tiles with root faces, UV bounds, and assigned reference nodes.
        [[nodiscard]] static std::vector<SplineTile> partition_spline_tiles(const SurfaceState &p_source,
                                                                            const std::optional<AxialChart> &p_chart,
                                                                            const FitOptions &p_options);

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
        [[nodiscard]] static SplineFit fit_spline_tiles(const SurfaceState &p_source, std::vector<SplineTile> p_tiles,
                                                        const std::optional<AxialChart> &p_chart,
                                                        const FitOptions &p_options);

        /// Assigns identical poles to common patch edges and corners in partition order.
        /// @param[in] p_tiles Parameter domains in partition order.
        /// @param[in,out] p_patches Interpolated patches in the same order; replaces their boundary poles.
        /// @param[in,out] p_checks Invalidate cached measurements when shared poles change.
        static void share_spline_boundaries(std::span<const SplineTile> p_tiles, std::span<SplinePatch> p_patches,
                                            std::span<SplineTileCheck> p_checks);

        /// Checks a fitted patch after its shared boundary poles have been assigned.
        /// @param[in] p_state Original surface supplying physical target positions.
        /// @param[in] p_tile Parameter domain and source nodes assigned to this patch.
        /// @param[in] p_patch Bicubic patch with the round's common seam poles.
        /// @param[in] p_chart Reference sphere chart used for mapping cube coordinates.
        /// @param[in] p_tolerance Sampled position tolerance in model units.
        /// @return Local error statistics, refinement intervals, and ordered seam normals.
        [[nodiscard]] static SplineTileCheck check_spline_tile(const SurfaceState &p_state, const SplineTile &p_tile,
                                                               const SplinePatch &p_patch,
                                                               const std::optional<AxialChart> &p_chart,
                                                               double p_tolerance);

        /// Embeds local patch parameters on the boundary of the chart cube.
        /// @param[in] p_tile Root face and its parameter bounds.
        /// @param[in] p_parameters Local UV coordinates in the unit square.
        /// @return Cube coordinates shared by touching patches.
        [[nodiscard]] static Point3 tile_cube_site(const SplineTile &p_tile, const Point2 &p_parameters);

        /// Splits all intersecting spline tiles along a common cube coordinate.
        /// @param[in] p_tiles Owned conforming tile partition.
        /// @param[in] p_axis Cube coordinate axis.
        /// @param[in] p_split_coordinate Root-coordinate position in [0,1].
        /// @return Updated partition with each node assigned to one child.
        [[nodiscard]] static std::vector<SplineTile> split_strip(std::vector<SplineTile> p_tiles, int p_axis,
                                                                 double p_split_coordinate);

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
        [[nodiscard]] static double spline_dot_product(const Point3 &p_first_vector, const Point3 &p_second_vector);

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
        [[nodiscard]] static CubicBasis evaluate_cubic_basis(std::span<const double> p_breaks, double p_parameter);

        /// Solves the banded interpolation equations along one tensor-product axis.
        /// @param[in] p_breaks Ordered distinct clamped breaks on this axis.
        /// @param[in] p_values Owned physical sample grid in line/stride order.
        /// @param[in] p_stride Distance between consecutive sites of one line.
        /// @param[in] p_lines Number of interpolation lines sharing the same matrix.
        /// @return Owned grid after solving all lines in all three physical coordinates.
        [[nodiscard]] static std::vector<Point3> solve_spline_axis(std::span<const double> p_breaks,
                                                                   std::vector<Point3> p_values, int p_stride,
                                                                   int p_lines);
    };
} // namespace cpgeo::detail
