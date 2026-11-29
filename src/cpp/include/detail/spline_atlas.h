#pragma once
#include "../types/surface_snapshot.h"
#include "../types/axial_chart.h"
#include "../types/spline_patch.h"
#include "../types/patch_evaluation.h"
#include <optional>
#include <span>

namespace cpgeo::detail
{
    /// Selects a logarithmic axial chart for two concentrated groups of reference knots.
    /// @param[in] geometry Reference nodes and their support radii.
    /// @return An axial chart for elongated parameterizations, or the standard cube chart.
    [[nodiscard]] std::optional<AxialChart> select_axial_chart(const SurfaceSnapshot &geometry);
    /// Maps a sphere site to its cube face coordinates in [-1,1].
    /// @param[in] point Reference-sphere site in world coordinates.
    /// @param[in] chart Axial chart or empty for the cube-sphere chart.
    /// @return Cube coordinates on the boundary of [-1,1]^3.
    [[nodiscard]] Point3 to_cube(const Point3 &point, const std::optional<AxialChart> &chart);
    /// Maps cube coordinates in [-1,1] to a unit reference direction.
    /// @param[in] cube Site on the boundary of [-1,1]^3.
    /// @param[in] chart Axial chart or empty for the cube-sphere chart.
    /// @return Unit reference direction in world coordinates.
    [[nodiscard]] Point3 from_cube(const Point3 &cube, const std::optional<AxialChart> &chart);
    /// Returns the two increasing coordinate axes that orient this cube face outward.
    /// @param[in] face Root face index in +X,-X,+Y,-Y,+Z,-Z order.
    /// @return Coordinate axes for increasing u and v.
    [[nodiscard]] std::array<int, 2> face_axes(Index face);
    /// Embeds root-face parameters in the cube.
    /// @param[in] face Root face index.
    /// @param[in] u Root parameter in [0,1].
    /// @param[in] v Root parameter in [0,1].
    /// @return Cube coordinates in [-1,1].
    [[nodiscard]] Point3 cube_site(Index face, double u, double v);
    /// Returns the Greville interpolation sites of a clamped cubic knot vector.
    /// @param[in] breaks Strictly increasing normalized knot breaks.
    /// @return One parameter per control point.
    [[nodiscard]] std::vector<double> spline_sites(std::span<const double> breaks);
    /// Solves the tensor-product interpolation equations on the Greville grid.
    /// @param[in] u Normalized knot breaks on the first axis.
    /// @param[in] v Normalized knot breaks on the second axis.
    /// @param[in] samples Physical grid sites with v varying fastest.
    /// @return Bicubic poles in the sample grid order.
    [[nodiscard]] std::vector<Point3> interpolate_grid(std::span<const double> u, std::span<const double> v,
                                                       std::vector<Point3> samples);
    /// Evaluates position and both tangent vectors in patch coordinates.
    /// @param[in] patch Fitted surface and its normalized knot breaks.
    /// @param[in] u Local parameter on the first axis.
    /// @param[in] v Local parameter on the second axis.
    /// @return Position, u tangent and v tangent.
    [[nodiscard]] PatchEvaluation evaluate_patch(const SplinePatch &patch, double u, double v);
} // namespace cpgeo::detail
