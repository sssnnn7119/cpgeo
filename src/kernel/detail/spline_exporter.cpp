#include "detail/spline_exporter.h"
#include "detail/surface_mapper.h"
#include "types/numerical_error.h"
#include "utils/parallel_rows.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <map>
#include <numbers>
#include <numeric>
#include <set>
#include <tuple>
#include <utility>

#ifdef CPGEO_WITH_GMSH
extern "C"
{
#include <gmshc.h>
}

#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <system_error>
#include <type_traits>
#endif

namespace cpgeo::detail
{
    double SplineExporter::spline_dot_product(const Point3 &p_first_vector, const Point3 &p_second_vector)
    {
        return std::inner_product(p_first_vector.begin(), p_first_vector.end(), p_second_vector.begin(), 0.);
    }
    Point3 SplineExporter::normalize_spline_direction(Point3 p_direction)
    {
        const auto length = std::sqrt(spline_dot_product(p_direction, p_direction));
        for (auto &component : p_direction)
            component /= length;
        return p_direction;
    }

    std::optional<AxialChart> SplineExporter::select_axial_chart(const SurfaceSnapshot &p_geometry)
    {
        std::array<Point3, 3> moment{};
        for (const auto &reference_node : p_geometry.m_reference_nodes)
            for (int row_axis = 0; row_axis < 3; ++row_axis)
                for (int column_axis = 0; column_axis < 3; ++column_axis)
                    moment[row_axis][column_axis] +=
                        reference_node[row_axis] * reference_node[column_axis] / p_geometry.m_reference_nodes.size();
        int axis = 0;
        for (int diagonal_axis = 1; diagonal_axis < 3; ++diagonal_axis)
            if (moment[diagonal_axis][diagonal_axis] > moment[axis][axis])
                axis = diagonal_axis;
        Point3 direction{};
        direction[axis] = 1;
        for (int power_iteration = 0; power_iteration < 32; ++power_iteration)
            direction = normalize_spline_direction({spline_dot_product(moment[0], direction),
                                                    spline_dot_product(moment[1], direction),
                                                    spline_dot_product(moment[2], direction)});
        if (spline_dot_product(direction,
                               {spline_dot_product(moment[0], direction), spline_dot_product(moment[1], direction),
                                spline_dot_product(moment[2], direction)}) < .68)
            return {};
        std::array<Point3, 2> poles{};
        std::array<double, 2> radii{};
        for (int side = 0; side < 2; ++side)
        {
            std::vector<double> scales;
            for (std::size_t node_index = 0; node_index < p_geometry.m_reference_nodes.size(); ++node_index)
                if ((spline_dot_product(direction, p_geometry.m_reference_nodes[node_index]) < 0) == bool(side))
                    scales.push_back(p_geometry.m_thresholds[node_index]);
            if (scales.empty())
                return {};
            std::sort(scales.begin(), scales.end());
            const auto smallest = scales.front();
            if (smallest <= 0 || scales[std::size_t(.9 * (scales.size() - 1))] < 16 * smallest)
                return {};
            for (std::size_t node_index = 0; node_index < p_geometry.m_reference_nodes.size(); ++node_index)
            {
                const auto reference_node = p_geometry.m_reference_nodes[node_index];
                if ((spline_dot_product(direction, reference_node) < 0) != bool(side))
                    continue;
                const double weight = std::pow(smallest / p_geometry.m_thresholds[node_index], 2);
                for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis)
                    poles[side][coordinate_axis] += weight * reference_node[coordinate_axis];
            }
            poles[side] = normalize_spline_direction(poles[side]);
            radii[side] = std::min(.25, 2 * smallest);
        }
        const auto north = poles[0], south = poles[1];
        const double cosine = spline_dot_product(north, south);
        if (cosine >= 0)
            return {};
        Point3 tangent = south;
        for (int node_index = 0; node_index < 3; ++node_index)
            tangent[node_index] -= cosine * north[node_index];
        if (spline_dot_product(tangent, tangent) < 1e-24)
        {
            axis = std::min_element(north.begin(), north.end(),
                                    [](double p_first_component, double p_second_component) {
                                        return std::abs(p_first_component) < std::abs(p_second_component);
                                    }) -
                   north.begin();
            for (int node_index = 0; node_index < 3; ++node_index)
                tangent[node_index] = (node_index == axis) - north[node_index] * north[axis];
        }
        tangent = normalize_spline_direction(tangent);
        Point3 bitangent{};
        for (int node_index = 0; node_index < 3; ++node_index)
            bitangent[node_index] = north[(node_index + 1) % 3] * tangent[(node_index + 2) % 3] -
                                    north[(node_index + 2) % 3] * tangent[(node_index + 1) % 3];
        return AxialChart{north,    tangent, bitangent, spline_dot_product(south, tangent) / (1 - cosine),
                          radii[0], radii[1]};
    }

    Point3 SplineExporter::to_cube(const Point3 &p_reference_point, const std::optional<AxialChart> &p_chart)
    {
        if (!p_chart)
        {
            const auto scale = std::max(
                {std::abs(p_reference_point[0]), std::abs(p_reference_point[1]), std::abs(p_reference_point[2])});
            return {p_reference_point[0] / scale, p_reference_point[1] / scale, p_reference_point[2] / scale};
        }
        const auto &axial_frame = *p_chart;
        using Complex = std::complex<double>;
        const Complex lateral_coordinate{spline_dot_product(p_reference_point, axial_frame.m_tangent),
                                         spline_dot_product(p_reference_point, axial_frame.m_bitangent)};
        const double axial_coordinate = spline_dot_product(p_reference_point, axial_frame.m_north);
        const Complex chart_numerator = axial_coordinate >= 0 ? lateral_coordinate : Complex(1 - axial_coordinate);
        const Complex chart_denominator =
            (axial_coordinate >= 0 ? Complex(1 + axial_coordinate) : std::conj(lateral_coordinate)) -
            axial_frame.m_inverse_pole * chart_numerator;
        const auto scaled_chart_coordinate = chart_numerator * std::conj(chart_denominator);
        const auto scale = std::max(std::abs(scaled_chart_coordinate.real()), std::abs(scaled_chart_coordinate.imag()));
        if (std::abs(chart_denominator) > 0 && scale <= axial_frame.m_north_radius * std::norm(chart_denominator))
        {
            const auto chart_coordinate = chart_numerator / chart_denominator / axial_frame.m_north_radius;
            return {chart_coordinate.real(), chart_coordinate.imag(), 1};
        }
        if (std::abs(chart_numerator) > 0 && scale <= axial_frame.m_south_radius * std::norm(chart_numerator))
        {
            const auto chart_coordinate = std::conj(chart_denominator / chart_numerator) / axial_frame.m_south_radius;
            return {chart_coordinate.real(), chart_coordinate.imag(), -1};
        }
        const auto chart_coordinate = chart_numerator / chart_denominator,
                   ray = chart_coordinate /
                         std::max(std::abs(chart_coordinate.real()), std::abs(chart_coordinate.imag()));
        const double lower_log_radius = -std::log(axial_frame.m_south_radius * std::abs(ray)),
                     upper_log_radius = std::log(axial_frame.m_north_radius * std::abs(ray));
        return {ray.real(), ray.imag(),
                2 * (std::log(std::abs(chart_coordinate)) - lower_log_radius) / (upper_log_radius - lower_log_radius) -
                    1};
    }

    Point3 SplineExporter::from_cube(const Point3 &p_cube, const std::optional<AxialChart> &p_chart)
    {
        if (!p_chart)
            return normalize_spline_direction(p_cube);
        const auto &axial_frame = *p_chart;
        using Complex = std::complex<double>;
        const Complex face_coordinate{p_cube[0], p_cube[1]};
        Complex chart_numerator, chart_denominator = 1.;
        if (p_cube[2] == 1)
            chart_numerator = axial_frame.m_north_radius * face_coordinate;
        else if (p_cube[2] == -1)
        {
            chart_numerator = 1.;
            chart_denominator = axial_frame.m_south_radius * std::conj(face_coordinate);
        }
        else
        {
            const double face_radius = std::abs(face_coordinate), axial_fraction = (1 + p_cube[2]) / 2;
            chart_numerator = std::exp(axial_fraction * std::log(axial_frame.m_north_radius * face_radius) -
                                       (1 - axial_fraction) * std::log(axial_frame.m_south_radius * face_radius)) *
                              face_coordinate / face_radius;
        }
        chart_denominator += axial_frame.m_inverse_pole * chart_numerator;
        const auto lateral = 2. * chart_numerator * std::conj(chart_denominator);
        Point3 reference_point{};
        for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis)
            reference_point[coordinate_axis] =
                ((std::norm(chart_denominator) - std::norm(chart_numerator)) * axial_frame.m_north[coordinate_axis] +
                 lateral.real() * axial_frame.m_tangent[coordinate_axis] +
                 lateral.imag() * axial_frame.m_bitangent[coordinate_axis]) /
                (std::norm(chart_denominator) + std::norm(chart_numerator));
        return reference_point;
    }

    std::array<int, 2> SplineExporter::face_axes(Index p_face)
    {
        std::array<int, 2> axes{(p_face / 2 + 1) % 3, (p_face / 2 + 2) % 3};
        if (p_face % 2)
            std::swap(axes[0], axes[1]);
        return axes;
    }
    Point3 SplineExporter::cube_site(Index p_face, double p_u_parameter, double p_v_parameter)
    {
        Point3 cube_point{};
        const auto [u_axis, v_axis] = face_axes(p_face);
        cube_point[p_face / 2] = p_face % 2 ? -1. : 1.;
        cube_point[u_axis] = 2 * p_u_parameter - 1;
        cube_point[v_axis] = 2 * p_v_parameter - 1;
        return cube_point;
    }

    // Distinct breaks include each clamped endpoint once.
    double SplineExporter::spline_knot(std::span<const double> p_breaks, int p_knot_index)
    {
        return p_breaks[std::clamp(p_knot_index - 3, 0, static_cast<int>(p_breaks.size()) - 1)];
    }
    std::vector<double> SplineExporter::spline_sites(std::span<const double> p_breaks)
    {
        std::vector<double> sites(p_breaks.size() + 2);
        for (int knot_index = 0; knot_index < static_cast<int>(sites.size()); ++knot_index)
            sites[knot_index] = (spline_knot(p_breaks, knot_index + 1) + spline_knot(p_breaks, knot_index + 2) +
                                 spline_knot(p_breaks, knot_index + 3)) /
                                3.;
        return sites;
    }

    // Four nonzero Cox-de Boor basis functions and their first derivatives.
    SplineExporter::CubicBasis SplineExporter::evaluate_cubic_basis(std::span<const double> p_breaks,
                                                                    double p_parameter)
    {
        const int first =
            std::clamp<int>(std::upper_bound(p_breaks.begin(), p_breaks.end(), p_parameter) - p_breaks.begin() - 1, 0,
                            p_breaks.size() - 2);
        std::array<double, 4> value{1}, derivative{};
        for (int degree = 1; degree <= 3; ++degree)
        {
            double carry = 0, derivative_carry = 0;
            for (int basis_index = 0; basis_index < degree; ++basis_index)
            {
                const auto start = spline_knot(p_breaks, first + 4 + basis_index - degree),
                           end = spline_knot(p_breaks, first + 4 + basis_index);
                const auto ratio = value[basis_index] / (end - start);
                value[basis_index] = carry + (end - p_parameter) * ratio;
                carry = (p_parameter - start) * ratio;
                if (degree == 3)
                {
                    derivative[basis_index] = derivative_carry - 3 * ratio;
                    derivative_carry = 3 * ratio;
                }
            }
            value[degree] = carry;
            derivative[degree] = derivative_carry;
        }
        return {first, value, derivative};
    }

    // Factor the collocation matrix once, then solve all coordinate lines of this axis.
    std::vector<Point3> SplineExporter::solve_spline_axis(std::span<const double> p_breaks,
                                                          std::vector<Point3> p_values, int p_stride, int p_lines)
    {
        const auto sites = spline_sites(p_breaks);
        const int site_count = static_cast<int>(sites.size());
        std::vector<std::array<double, 7>> band(site_count);
        for (int pivot_row = 0; pivot_row < site_count; ++pivot_row)
        {
            const auto [start, basis_values, basis_derivatives] = evaluate_cubic_basis(p_breaks, sites[pivot_row]);
            for (int basis_index = 0; basis_index < 4; ++basis_index)
                band[pivot_row][start + basis_index - pivot_row + 3] = basis_values[basis_index];
        }
        for (int pivot_row = 0; pivot_row < site_count; ++pivot_row)
            for (int band_row = pivot_row + 1; band_row < std::min(pivot_row + 4, site_count); ++band_row)
            {
                auto &factor = band[band_row][pivot_row - band_row + 3];
                factor /= band[pivot_row][3];
                for (int band_column = pivot_row + 1; band_column < std::min(pivot_row + 4, site_count); ++band_column)
                    band[band_row][band_column - band_row + 3] -= factor * band[pivot_row][band_column - pivot_row + 3];
            }
        for (int line_index = 0; line_index < p_lines; ++line_index)
        {
            const int base = p_stride == 1 ? line_index * site_count : line_index;
            const auto row = [&](int p_site_index) -> Point3 & {
                return p_values[base + p_site_index * p_stride];
            };
            for (int site_index = 0; site_index < site_count; ++site_index)
                for (int neighbor_column = std::max(0, site_index - 3); neighbor_column < site_index; ++neighbor_column)
                    for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis)
                        row(site_index)[coordinate_axis] -=
                            band[site_index][neighbor_column - site_index + 3] * row(neighbor_column)[coordinate_axis];
            for (int site_index = site_count - 1; site_index >= 0; --site_index)
            {
                for (int neighbor_column = site_index + 1; neighbor_column < std::min(site_index + 4, site_count);
                     ++neighbor_column)
                    for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis)
                        row(site_index)[coordinate_axis] -=
                            band[site_index][neighbor_column - site_index + 3] * row(neighbor_column)[coordinate_axis];
                for (auto &coordinate : row(site_index))
                    coordinate /= band[site_index][3];
            }
        }
        return p_values;
    }

    SplineExporter::PatchEvaluation SplineExporter::evaluate_patch(const SplinePatch &p_patch,
                                                                   const CubicBasis &p_u_basis,
                                                                   const CubicBasis &p_v_basis, const bool p_tangents)
    {
        const auto &[u_start_index, u_basis_values, u_basis_derivatives] = p_u_basis;
        const auto &[v_start_index, v_basis_values, v_basis_derivatives] = p_v_basis;
        const auto v_pole_count = p_patch.m_v_breaks.size() + 2;
        PatchEvaluation result{};
        for (int u_basis_index = 0; u_basis_index < 4; ++u_basis_index)
            for (int v_basis_index = 0; v_basis_index < 4; ++v_basis_index)
            {
                const auto &pole =
                    p_patch.m_poles[(u_start_index + u_basis_index) * v_pole_count + v_start_index + v_basis_index];
                for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis)
                {
                    result.m_position[coordinate_axis] +=
                        u_basis_values[u_basis_index] * v_basis_values[v_basis_index] * pole[coordinate_axis];
                    if (!p_tangents)
                        continue;
                    result.m_tangent_u[coordinate_axis] +=
                        u_basis_derivatives[u_basis_index] * v_basis_values[v_basis_index] * pole[coordinate_axis];
                    result.m_tangent_v[coordinate_axis] +=
                        u_basis_values[u_basis_index] * v_basis_derivatives[v_basis_index] * pole[coordinate_axis];
                }
            }
        return result;
    }

    /// Splits all intersecting rectangles along a common cube coordinate.
    /// @param[in] p_tiles Current conforming partition.
    /// @param[in] p_axis Cube coordinate axis.
    /// @param[in] p_split_coordinate Root-coordinate position in [0,1].
    /// @return Updated partition with each node assigned to one child.
    std::vector<SplineExporter::SplineTile> SplineExporter::split_strip(std::vector<SplineTile> p_tiles, int p_axis,
                                                                        double p_split_coordinate)
    {
        const auto count = p_tiles.size();
        for (std::size_t tile_index = 0; tile_index < count; ++tile_index)
        {
            const auto axes = face_axes(p_tiles[tile_index].m_face);
            if (axes[0] != p_axis && axes[1] != p_axis)
                continue;
            const int split_axis = axes[1] == p_axis;
            const auto range = p_tiles[tile_index].m_bounds;
            if (p_split_coordinate <= range[2 * split_axis] || p_split_coordinate >= range[2 * split_axis + 1])
                continue;
            SplineTile upper{p_tiles[tile_index].m_face, range, {}};
            upper.m_bounds[2 * split_axis] = p_split_coordinate;
            p_tiles[tile_index].m_bounds[2 * split_axis + 1] = p_split_coordinate;
            std::erase_if(p_tiles[tile_index].m_nodes, [&](const Point2 p_tile_node) {
                if (p_tile_node[split_axis] < p_split_coordinate)
                    return false;
                upper.m_nodes.push_back(p_tile_node);
                return true;
            });
            p_tiles.push_back(std::move(upper));
        }
        return p_tiles;
    }

    std::vector<SplineExporter::SplineTile> SplineExporter::partition_spline_tiles(
        const SurfaceState &p_state, const std::optional<AxialChart> &p_chart, const FitOptions &p_options)
    {
        std::vector<SplineTile> tiles;
        for (Index face = 0; face < 6; ++face)
            tiles.push_back({face, {0, 1, 0, 1}, {}});
        for (const auto &reference_node : p_state.m_geometry.m_reference_nodes)
        {
            const auto cube = to_cube(reference_node, p_chart);
            const int axis = std::max_element(cube.begin(), cube.end(),
                                              [](double p_first_component, double p_second_component) {
                                                  return std::abs(p_first_component) < std::abs(p_second_component);
                                              }) -
                             cube.begin();
            const int face = 2 * axis + (cube[axis] < 0);
            const auto [u_axis, v_axis] = face_axes(face);
            tiles[face].m_nodes.push_back({(cube[u_axis] + 1) / 2, (cube[v_axis] + 1) / 2});
        }
        // Carry each cut across its parallel strips so all neighbouring patches have matching edges.
        for (;;)
        {
            const auto crowded =
                std::max_element(tiles.begin(), tiles.end(), [](const auto &p_first_tile, const auto &p_second_tile) {
                    return p_first_tile.m_nodes.size() < p_second_tile.m_nodes.size();
                });
            if (crowded->m_nodes.size() <= p_options.m_target_nodes)
                break;
            const auto &tile = *crowded;
            const auto &bounds = tile.m_bounds;
            int direction = (bounds[3] - bounds[2] > bounds[1] - bounds[0]);
            std::vector<double> values;
            for (int attempt = 0; attempt < 2; ++attempt)
            {
                values.clear();
                for (const auto tile_node : tile.m_nodes)
                    values.push_back(tile_node[direction]);
                std::sort(values.begin(), values.end());
                if (values.back() - values.front() > 1e-13)
                    break;
                direction = 1 - direction;
            }
            if (values.back() == values.front())
                break;
            const auto median_index = values.size() / 2;
            double split_coordinate = (values[median_index - 1] + values[median_index]) / 2;
            if (split_coordinate <= values.front() || split_coordinate >= values.back())
                split_coordinate = std::midpoint(values.front(), values.back());
            // Prefer a common dyadic cut when it balances this strip. This
            // avoids propagating almost identical median cuts across the atlas.
            const double middle = std::midpoint(bounds[2 * direction], bounds[2 * direction + 1]);
            const auto lower = std::lower_bound(values.begin(), values.end(), middle) - values.begin();
            if (lower > 0 && std::size_t(lower) < values.size() &&
                std::min(std::size_t(lower), values.size() - lower) * 4 >= values.size())
                split_coordinate = middle;
            if (!(split_coordinate > values.front() && split_coordinate <= values.back()))
                break;
            const int axis = face_axes(tile.m_face)[direction];
            tiles = split_strip(std::move(tiles), axis, split_coordinate);
        }
        return tiles;
    }

    Point3 SplineExporter::tile_cube_site(const SplineTile &p_tile, const Point2 &p_parameters)
    {
        return cube_site(p_tile.m_face, std::lerp(p_tile.m_bounds[0], p_tile.m_bounds[1], p_parameters[0]),
                         std::lerp(p_tile.m_bounds[2], p_tile.m_bounds[3], p_parameters[1]));
    }

    void SplineExporter::share_spline_boundaries(const std::span<const SplineTile> p_tiles,
                                                 const std::span<SplinePatch> p_patches,
                                                 const std::span<SplineTileCheck> p_checks)
    {
        // The earliest tile in partition order owns each boundary pole, including cube corners.
        std::map<Point3, Point3> seam_poles;
        for (std::size_t tile_index = 0; tile_index < p_tiles.size(); ++tile_index)
        {
            auto &patch = p_patches[tile_index];
            const auto u_sites = spline_sites(patch.m_u_breaks), v_sites = spline_sites(patch.m_v_breaks);
            for (std::size_t u_index = 0; u_index < u_sites.size(); ++u_index)
            {
                const auto stride = (u_index == 0 || u_index + 1 == u_sites.size()) ? 1 : v_sites.size() - 1;
                for (std::size_t v_index = 0; v_index < v_sites.size(); v_index += stride)
                {
                    const auto site = tile_cube_site(p_tiles[tile_index], {u_sites[u_index], v_sites[v_index]});
                    auto &pole = patch.m_poles[u_index * v_sites.size() + v_index];
                    const auto &shared = seam_poles.try_emplace(site, pole).first->second;
                    if (shared != pole)
                    {
                        pole = shared;
                        p_checks[tile_index] = {};
                    }
                }
            }
        }
    }

    SplineExporter::SplineTileCheck SplineExporter::check_spline_tile(const SurfaceState &p_state,
                                                                      const SplineTile &p_tile,
                                                                      const SplinePatch &p_patch,
                                                                      const std::optional<AxialChart> &p_chart,
                                                                      const double p_tolerance)
    {
        const auto probes = [](const std::vector<double> &p_breaks) {
            std::vector<double> sites;
            sites.reserve(4 * (p_breaks.size() - 1) + 1);
            for (std::size_t interval = 1; interval < p_breaks.size(); ++interval)
                for (int sample = 0; sample < 4; ++sample)
                    sites.push_back(std::lerp(p_breaks[interval - 1], p_breaks[interval], sample * .25));
            sites.push_back(1);
            return sites;
        };
        const auto probe_bases = [](std::span<const double> p_breaks, std::span<const double> p_sites) {
            std::vector<CubicBasis> result;
            result.reserve(p_sites.size());
            for (const double site : p_sites)
                result.push_back(evaluate_cubic_basis(p_breaks, site));
            return result;
        };
        const auto u_probes = probes(p_patch.m_u_breaks), v_probes = probes(p_patch.m_v_breaks);
        const auto u_bases = probe_bases(p_patch.m_u_breaks, u_probes);
        const auto v_bases = probe_bases(p_patch.m_v_breaks, v_probes);
        SplineTileCheck check;
        check.m_sample_count = u_probes.size() * v_probes.size() + p_tile.m_nodes.size();
        check.m_split_intervals[0].resize(p_patch.m_u_breaks.size() - 1);
        check.m_split_intervals[1].resize(p_patch.m_v_breaks.size() - 1);
        SurfaceMapper::PositionWorkspace workspace;
        // Each validation site supplies a physical sample for the directional error indicator.
        struct Probe
        {
            Point3 m_target;
            double m_error;
        };
        const auto measure = [&](const Point2 &p_parameters, const CubicBasis &p_u_basis, const CubicBasis &p_v_basis) {
            const bool boundary =
                p_parameters[0] == 0 || p_parameters[1] == 0 || p_parameters[0] == 1 || p_parameters[1] == 1;
            const auto [position, tangent_u, tangent_v] = evaluate_patch(p_patch, p_u_basis, p_v_basis, boundary);
            const auto reference = from_cube(tile_cube_site(p_tile, p_parameters), p_chart);
            const auto target = SurfaceMapper::evaluate_position(p_state, reference, workspace);
            const double error = std::hypot(position[0] - target[0], position[1] - target[1], position[2] - target[2]);
            if (!std::isfinite(error))
                throw NumericalError("Nonfinite patch fit");
            check.m_squared_error_sum += error * error;
            check.m_max_error = std::max(check.m_max_error, error);
            if (boundary)
            {
                Point3 normal{};
                for (int axis = 0; axis < 3; ++axis)
                    normal[axis] = tangent_u[(axis + 1) % 3] * tangent_v[(axis + 2) % 3] -
                                   tangent_u[(axis + 2) % 3] * tangent_v[(axis + 1) % 3];
                const double length = std::hypot(normal[0], normal[1], normal[2]);
                if (length > 0)
                {
                    for (auto &component : normal)
                        component /= length;
                    check.m_seam_probes.push_back({p_parameters, normal});
                }
            }
            return Probe{target, error};
        };

        // The source nodes supplement the uniform probes, including in narrow support regions.
        const auto u_spans = p_patch.m_u_breaks.size() - 1;
        const auto v_spans = p_patch.m_v_breaks.size() - 1;
        std::vector<bool> node_errors(u_spans * v_spans);
        for (const auto &node : p_tile.m_nodes)
        {
            const Point2 parameters{
                std::clamp((node[0] - p_tile.m_bounds[0]) / (p_tile.m_bounds[1] - p_tile.m_bounds[0]), 0., 1.),
                std::clamp((node[1] - p_tile.m_bounds[2]) / (p_tile.m_bounds[3] - p_tile.m_bounds[2]), 0., 1.)};
            const auto u_basis = evaluate_cubic_basis(p_patch.m_u_breaks, parameters[0]);
            const auto v_basis = evaluate_cubic_basis(p_patch.m_v_breaks, parameters[1]);
            if (measure(parameters, u_basis, v_basis).m_error > p_tolerance)
                node_errors[u_basis.m_first * v_spans + v_basis.m_first] = true;
        }

        // Five equally spaced samples annihilate a cubic under a fourth difference.
        // Compare the target's departures from cubic behaviour in the two directions.
        const auto width = v_probes.size();
        std::vector<Probe> rows(5 * width);
        const auto fourth_difference = [&](std::size_t p_first, std::size_t p_stride) {
            double squared = 0;
            for (int axis = 0; axis < 3; ++axis)
            {
                const auto value = [&](int p_offset) {
                    return rows[p_first + p_offset * p_stride].m_target[axis];
                };
                const double delta = value(0) - 4 * value(1) + 6 * value(2) - 4 * value(3) + value(4);
                squared += delta * delta;
            }
            return squared;
        };

        for (std::size_t u_span = 0; u_span < u_spans; ++u_span)
        {
            // Adjacent cells share the last probe row. Visit every grid site exactly once.
            if (u_span)
                std::copy_n(rows.begin() + 4 * width, width, rows.begin());
            for (std::size_t row = u_span ? 1 : 0; row <= 4; ++row)
            {
                const auto u_index = 4 * u_span + row;
                for (std::size_t column = 0; column < width; ++column)
                    rows[row * width + column] =
                        measure({u_probes[u_index], v_probes[column]}, u_bases[u_index], v_bases[column]);
            }
            for (std::size_t v_span = 0; v_span < v_spans; ++v_span)
            {
                const auto first = 4 * v_span;
                bool refine = node_errors[u_span * v_spans + v_span];
                for (std::size_t row = 0; row <= 4 && !refine; ++row)
                    for (std::size_t column = first; column <= first + 4; ++column)
                        if (rows[row * width + column].m_error > p_tolerance)
                        {
                            refine = true;
                            break;
                        }
                if (!refine)
                    continue;

                double u_variation = 0, v_variation = 0;
                for (std::size_t offset = 0; offset <= 4; ++offset)
                {
                    u_variation = std::max(u_variation, fourth_difference(first + offset, width));
                    v_variation = std::max(v_variation, fourth_difference(offset * width + first, 1));
                }
                if (u_variation >= v_variation)
                    check.m_split_intervals[0][u_span] = true;
                if (v_variation >= u_variation)
                    check.m_split_intervals[1][v_span] = true;
            }
        }
        return check;
    }

    SplineFit SplineExporter::fit_spline_tiles(const SurfaceState &p_state, std::vector<SplineTile> p_tiles,
                                               const std::optional<AxialChart> &p_chart, const FitOptions &p_options)
    {
        using Strip = std::tuple<int, double, double>;
        const auto strip = [](const SplineTile &p_tile, int p_parameter_axis) -> Strip {
            return {face_axes(p_tile.m_face)[p_parameter_axis], p_tile.m_bounds[2 * p_parameter_axis],
                    p_tile.m_bounds[2 * p_parameter_axis + 1]};
        };
        std::map<Strip, std::vector<double>> breaks;
        for (const auto &tile : p_tiles)
            for (int parameter_axis = 0; parameter_axis < 2; ++parameter_axis)
                breaks[strip(tile, parameter_axis)] = {0, 1};
        int normal_passes = 0;
        std::map<Strip, int> refinement_depth;
        SplineFit fit;
        fit.m_chart = p_chart;
        std::vector<SplineTileCheck> checks;
        for (;;)
        {
            fit.m_max_error = 0;
            fit.m_max_seam_angle_deg = 0;
            std::size_t samples = 0;
            double squared_sum = 0;
            std::optional<Strip> unresolved;
            std::map<Strip, std::set<double>> proposed;
            const auto &round_breaks = std::as_const(breaks);
            // Refit the tiles affected by this round's knot insertions.
            fit.m_patches.resize(p_tiles.size());
            checks.resize(p_tiles.size());
            utils::for_each_row<1>(p_tiles.size(), [&](const std::size_t p_tile_index) {
                const auto &tile = p_tiles[p_tile_index];
                auto &patch = fit.m_patches[p_tile_index];
                const auto &u_breaks = round_breaks.at(strip(tile, 0));
                const auto &v_breaks = round_breaks.at(strip(tile, 1));
                if (patch.m_bounds == tile.m_bounds && patch.m_u_breaks == u_breaks && patch.m_v_breaks == v_breaks)
                    return;
                checks[p_tile_index] = {};
                patch.m_root_face = tile.m_face;
                patch.m_bounds = tile.m_bounds;
                patch.m_source_node_count = tile.m_nodes.size();
                patch.m_u_breaks = u_breaks;
                patch.m_v_breaks = v_breaks;
                const auto u_sites = spline_sites(patch.m_u_breaks), v_sites = spline_sites(patch.m_v_breaks);
                SurfaceMapper::PositionWorkspace workspace;
                auto positions = std::move(patch.m_poles);
                positions.clear();
                positions.reserve(u_sites.size() * v_sites.size());
                for (const double u_parameter : u_sites)
                    for (const double v_parameter : v_sites)
                    {
                        const auto reference = from_cube(tile_cube_site(tile, {u_parameter, v_parameter}), p_chart);
                        positions.push_back(SurfaceMapper::evaluate_position(p_state, reference, workspace));
                    }
                const int v_count = static_cast<int>(v_sites.size());
                auto u_poles = solve_spline_axis(patch.m_u_breaks, std::move(positions), v_count, v_count);
                patch.m_poles =
                    solve_spline_axis(patch.m_v_breaks, std::move(u_poles), 1, static_cast<int>(u_sites.size()));
            });

            // Shared poles can also invalidate a neighbour's previous measurements.
            share_spline_boundaries(p_tiles, fit.m_patches, checks);
            utils::for_each_row<1>(p_tiles.size(), [&](const std::size_t p_tile_index) {
                auto &check = checks[p_tile_index];
                if (!check.m_sample_count)
                    check = check_spline_tile(p_state, p_tiles[p_tile_index], fit.m_patches[p_tile_index], p_chart,
                                              p_options.m_tolerance);
            });

            // Accumulate in partition order so thread counts give the same decisions.
            for (std::size_t tile_index = 0; tile_index < checks.size(); ++tile_index)
            {
                const auto &tile = p_tiles[tile_index];
                const auto &check = checks[tile_index];
                const auto &patch = fit.m_patches[tile_index];
                samples += check.m_sample_count;
                squared_sum += check.m_squared_error_sum;
                if (check.m_max_error > fit.m_max_error && check.m_max_error > p_options.m_tolerance)
                {
                    const auto u_strip = strip(tile, 0), v_strip = strip(tile, 1);
                    const double u_width = (tile.m_bounds[1] - tile.m_bounds[0]) / (patch.m_u_breaks.size() - 1);
                    const double v_width = (tile.m_bounds[3] - tile.m_bounds[2]) / (patch.m_v_breaks.size() - 1);
                    const auto marked = [&](int p_axis) {
                        const auto &flags = check.m_split_intervals[p_axis];
                        return std::find(flags.begin(), flags.end(), true) != flags.end();
                    };
                    // At the span limit split the requested strip. Use width to break a two-axis tie.
                    unresolved = marked(0) && (!marked(1) || u_width >= v_width) ? u_strip : v_strip;
                    if (refinement_depth[*unresolved] >= 6)
                        unresolved = *unresolved == u_strip ? v_strip : u_strip;
                }
                fit.m_max_error = std::max(fit.m_max_error, check.m_max_error);
                for (int axis = 0; axis < 2; ++axis)
                {
                    const auto key = strip(tile, axis);
                    const auto &axis_breaks = round_breaks.at(key);
                    for (std::size_t interval = 0; interval < check.m_split_intervals[axis].size(); ++interval)
                        if (check.m_split_intervals[axis][interval])
                            proposed[key].insert(std::midpoint(axis_breaks[interval], axis_breaks[interval + 1]));
                }
            }
            fit.m_rms_error = std::sqrt(squared_sum / samples);
            if (fit.m_max_error <= p_options.m_tolerance)
            {
                // Only a position-converged round can return seam statistics or refine by angle.
                // Both patches share the tangent along the seam. Refine the two transverse derivatives.
                const auto refine_boundary = [&](const SplineTile &p_tile, const Point2 &p_parameters) {
                    for (int axis = 0; axis < 2; ++axis)
                    {
                        if (p_parameters[axis] != 0 && p_parameters[axis] != 1)
                            continue;
                        const auto key = strip(p_tile, axis);
                        const auto &knots = round_breaks.at(key);
                        const auto interval = p_parameters[axis] == 0 ? 0 : knots.size() - 2;
                        proposed[key].insert(std::midpoint(knots[interval], knots[interval + 1]));
                    }
                };
                struct SeamOwner
                {
                    std::size_t m_tile;
                    SeamProbe m_probe;
                };
                std::map<Point3, SeamOwner> seam_normals;
                for (std::size_t tile_index = 0; tile_index < checks.size(); ++tile_index)
                {
                    const auto &tile = p_tiles[tile_index];
                    for (const auto &probe : checks[tile_index].m_seam_probes)
                    {
                        const auto site = tile_cube_site(tile, probe.m_parameters);
                        const auto [entry, first] = seam_normals.try_emplace(site, SeamOwner{tile_index, probe});
                        if (first)
                            continue;
                        const auto &owner = entry->second;
                        const auto &normal = probe.m_normal;
                        const double cosine =
                            std::inner_product(normal.begin(), normal.end(), owner.m_probe.m_normal.begin(), 0.);
                        const double angle = std::acos(std::clamp(cosine, -1., 1.)) * 180 / std::numbers::pi;
                        fit.m_max_seam_angle_deg = std::max(fit.m_max_seam_angle_deg, angle);
                        if (normal_passes < 2 && angle > .24)
                        {
                            refine_boundary(tile, probe.m_parameters);
                            refine_boundary(p_tiles[owner.m_tile], owner.m_probe.m_parameters);
                        }
                    }
                }
                if (proposed.empty() || normal_passes++ >= 2)
                    return fit;
            }
            bool refined = false;
            for (auto &[key, new_points] : proposed)
            {
                auto &strip_breaks = breaks.at(key);
                for (auto break_coordinate : new_points)
                {
                    if (strip_breaks.size() - 1 >= p_options.m_max_spans)
                        break;
                    strip_breaks.push_back(break_coordinate);
                    refined = true;
                }
                std::sort(strip_breaks.begin(), strip_breaks.end());
            }
            if (!refined)
            {
                if (fit.m_max_error <= p_options.m_tolerance)
                    return fit;
                if (!unresolved || p_options.m_max_spans < 4 || refinement_depth[*unresolved] >= 6)
                    throw NumericalError("B-spline fit exceeds sampled position tolerance at span limit");
                const auto [axis, lower_bound, upper_bound] = *unresolved;
                // Divide the existing spans evenly, even when they cluster near one endpoint.
                const auto &parent = breaks.at(*unresolved);
                const auto middle = parent[parent.size() / 2];
                const auto cut = std::lerp(lower_bound, upper_bound, middle);
                if (!(cut > lower_bound && cut < upper_bound))
                    throw NumericalError("Spline tile reached coordinate precision");
                // split_strip keeps earlier indices and appends the new children.
                // Changed bounds trigger a refit. Seam sharing checks their neighbours.
                p_tiles = split_strip(std::move(p_tiles), axis, cut);
                for (int half = 0; half < 2; ++half)
                {
                    const Strip child{axis, half ? cut : lower_bound, half ? upper_bound : cut};
                    auto &strip_breaks = breaks[child];
                    strip_breaks = {0};
                    const double start = half ? middle : 0.;
                    const double end = half ? 1. : middle;
                    for (const double knot : parent)
                        if (knot > start && knot < end)
                            strip_breaks.push_back((knot - start) / (end - start));
                    strip_breaks.push_back(1);
                    refinement_depth[child] = refinement_depth[*unresolved] + 1;
                }
            }
        }
    }

    SplineFit SplineExporter::fit(const SurfaceState &p_state, const FitOptions &p_options)
    {
        if (!(p_options.m_tolerance > 0) || !std::isfinite(p_options.m_tolerance) || p_options.m_max_spans < 1 ||
            p_options.m_max_spans > 128 || !p_options.m_target_nodes)
            throw std::invalid_argument("Invalid patch fit options");
        const auto chart = select_axial_chart(p_state.m_geometry);
        auto tiles = partition_spline_tiles(p_state, chart, p_options);
        return fit_spline_tiles(p_state, std::move(tiles), chart, p_options);
    }

    namespace fs = std::filesystem;

#ifdef CPGEO_WITH_GMSH
    namespace
    {
        // All callers share Gmsh's current model and OpenCASCADE's STEP unit settings.
        std::mutex writer_mutex;

        /// Check the C API status before consuming any geometric result.
        template <class Function, class... Args> auto call(Function p_function, Args... p_args)
        {
            int error = 0;
            if constexpr (std::is_void_v<std::invoke_result_t<Function, Args..., int *>>)
            {
                p_function(p_args..., &error);
                if (error)
                    throw std::invalid_argument("Gmsh STEP operation failed");
            }
            else
            {
                const auto tag = p_function(p_args..., &error);
                if (error)
                    throw std::invalid_argument("Gmsh STEP construction failed");
                return tag;
            }
        }

        /// Keep the caller's model and options intact while constructing a private solid.
        class StepSession
        {
          public:
            StepSession() = default;
            StepSession(const StepSession &) = delete;
            StepSession &operator=(const StepSession &) = delete;

            /// Enter a new model after capturing any existing session's current settings.
            void start(const std::string &p_name)
            {
                if (!call(gmshIsInitialized))
                {
                    call(gmshInitialize, 0, nullptr, 0, 0);
                    m_owned = true;
                }
                else
                {
                    char *name = nullptr;
                    call(gmshModelGetCurrent, &name);
                    m_previous.reset(name);
                    char *unit = nullptr;
                    call(gmshOptionGetString, "Geometry.OCCTargetUnit", &unit);
                    m_unit.reset(unit);
                    call(gmshOptionGetNumber, "General.Terminal", &m_terminal);
                    call(gmshOptionGetNumber, "Geometry.Tolerance", &m_tolerance);
                    call(gmshOptionGetNumber, "Geometry.OCCExportOnlyVisible", &m_visible_only);
                    m_restore = true;
                }
                call(gmshOptionSetNumber, "General.Terminal", 0.);
                call(gmshOptionSetNumber, "Geometry.Tolerance", 1.e-7);
                call(gmshOptionSetNumber, "Geometry.OCCExportOnlyVisible", 1.);
                call(gmshOptionSetString, "Geometry.OCCTargetUnit", "MM");
                call(gmshModelAdd, p_name.c_str());
                m_added = true;
            }

            ~StepSession()
            {
                int ignored = 0;
                if (m_owned)
                    gmshFinalize(&ignored);
                else if (m_restore)
                {
                    if (m_added)
                    {
                        gmshModelRemove(&ignored);
                        gmshModelSetCurrent(m_previous.get(), &ignored);
                    }
                    gmshOptionSetString("Geometry.OCCTargetUnit", m_unit.get(), &ignored);
                    gmshOptionSetNumber("Geometry.OCCExportOnlyVisible", m_visible_only, &ignored);
                    gmshOptionSetNumber("Geometry.Tolerance", m_tolerance, &ignored);
                    gmshOptionSetNumber("General.Terminal", m_terminal, &ignored);
                }
            }

          private:
            bool m_owned = false;
            bool m_added = false;
            bool m_restore = false;
            std::unique_ptr<char, decltype(&gmshFree)> m_previous{nullptr, gmshFree};
            std::unique_ptr<char, decltype(&gmshFree)> m_unit{nullptr, gmshFree};
            double m_terminal = 0.;
            double m_tolerance = 0.;
            double m_visible_only = 0.;
        };

        /// Clamped bicubic axes have four copies of each endpoint and simple interior knots.
        std::vector<int> multiplicities(const std::vector<double> &p_breaks)
        {
            if (p_breaks.size() < 2 || p_breaks.size() > 129 || p_breaks.front() != 0. || p_breaks.back() != 1.)
                throw std::invalid_argument("Invalid cubic knot partition");
            for (std::size_t index = 1; index < p_breaks.size(); ++index)
                if (!(p_breaks[index] > p_breaks[index - 1]))
                    throw std::invalid_argument("Expected increasing distinct knots");
            std::vector<int> result(p_breaks.size(), 1);
            result.front() = result.back() = 4;
            return result;
        }

        /// Convert one v-fast CPGEO control net to Gmsh's u-fast point ordering.
        int add_patch(const SplinePatch &p_patch)
        {
            const auto &u = p_patch.m_u_breaks;
            const auto &v = p_patch.m_v_breaks;
            const auto u_counts = multiplicities(u);
            const auto v_counts = multiplicities(v);
            const auto rows = u.size() + 2;
            const auto columns = v.size() + 2;
            if (p_patch.m_poles.size() != rows * columns)
                throw std::invalid_argument("Inconsistent bicubic control net");

            std::vector<int> points;
            points.reserve(rows * columns);
            for (std::size_t column = 0; column < columns; ++column)
                for (std::size_t row = 0; row < rows; ++row)
                {
                    const auto &point = p_patch.m_poles[row * columns + column];
                    if (!std::ranges::all_of(point, [](double p_value) { return std::isfinite(p_value); }))
                        throw std::invalid_argument("Invalid spline pole");
                    points.push_back(call(gmshModelOccAddPoint, point[0], point[1], point[2], 0., -1));
                }
            return call(gmshModelOccAddBSplineSurface, points.data(), points.size(), static_cast<int>(rows), -1, 3, 3,
                        nullptr, 0, u.data(), u.size(), v.data(), v.size(), u_counts.data(), u_counts.size(),
                        v_counts.data(), v_counts.size(), nullptr, 0, 0);
        }

        /// Return the combined topological boundary as dimension-tag pairs.
        std::vector<int> boundary(std::span<const int> p_entities)
        {
            int *data = nullptr;
            std::size_t count = 0;
            call(gmshModelGetBoundary, p_entities.data(), p_entities.size(), &data, &count, 1, 0, 0);
            const std::unique_ptr<int, decltype(&gmshFree)> owner(data, gmshFree);
            if (!count)
                return {};
            return {data, data + count};
        }

        /// Sew all input patches and select the closed solid for export.
        void build_solid(const std::span<const SplinePatch> p_patches)
        {
            std::vector<int> faces;
            faces.reserve(p_patches.size());
            for (const auto &patch : p_patches)
                faces.push_back(add_patch(patch));
            const int shell = call(gmshModelOccAddSurfaceLoop, faces.data(), faces.size(), -1, 1);
            const int volume = call(gmshModelOccAddVolume, &shell, 1, -1);
            call(gmshModelOccSynchronize);

            const int entity[] = {3, volume};
            const auto sewn = boundary(entity);
            if (sewn.size() != faces.size() * 2 || !boundary(sewn).empty())
                throw std::invalid_argument("Expected a single closed shell covering the fitted faces");
            double mass = 0.;
            call(gmshModelOccGetMass, 3, volume, &mass);
            if (!std::isfinite(mass) || mass <= 0.)
                throw std::invalid_argument("Expected a positive solid volume");

            // OCC removal scans the growing topology for each pole. Select the solid
            // once and let StepSession release all construction geometry together.
            int *all = nullptr;
            std::size_t count = 0;
            call(gmshModelGetEntities, &all, &count, -1);
            const std::unique_ptr<int, decltype(&gmshFree)> owner(all, gmshFree);
            call(gmshModelSetVisibility, all, count, 0, 0);
            call(gmshModelSetVisibility, entity, 2, 1, 0);
        }
    } // namespace

    void SplineExporter::write_step(const std::span<const SplinePatch> p_patches, const fs::path &p_path)
    {
        if (p_patches.empty() || p_path.filename().empty() ||
            p_path.native().find(fs::path::value_type{}) != fs::path::string_type::npos)
            throw std::invalid_argument("Expected spline patches and a STEP file path");

        const std::lock_guard lock(writer_mutex);
        const auto name = "cpgeo-step-" + std::to_string(std::random_device{}());
        StepSession session;
        session.start(name);
        build_solid(p_patches);

        // A fixed suffix selects the STEP writer, including for a destination named *.stp.
        const auto directory = p_path.parent_path() / ("." + name);
        const auto temporary = directory / "solid.step";
        if (!fs::create_directory(directory))
            throw fs::filesystem_error("Create STEP directory", directory,
                                       std::make_error_code(std::errc::file_exists));
        try
        {
            const auto path = temporary.u8string();
            int error = 0;
            gmshWrite(std::string(path.begin(), path.end()).c_str(), &error);
            if (error || !fs::is_regular_file(temporary) || !fs::file_size(temporary))
                throw fs::filesystem_error("Write STEP", temporary, std::make_error_code(std::errc::io_error));
            fs::rename(temporary, p_path);
        }
        catch (...)
        {
            std::error_code ignored;
            fs::remove(temporary, ignored);
            fs::remove(directory, ignored);
            throw;
        }
        std::error_code ignored;
        fs::remove(directory, ignored);
    }
#else
    void SplineExporter::write_step(std::span<const SplinePatch>, const fs::path &)
    {
        throw GmshUnavailable("STEP export requires a build with the Gmsh SDK");
    }
#endif
} // namespace cpgeo::detail
