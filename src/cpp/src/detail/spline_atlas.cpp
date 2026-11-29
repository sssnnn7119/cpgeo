#include "detail/spline_atlas.h"
#include "types/cubic_basis.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <numeric>

namespace cpgeo::detail
{
    static double dot_product(const Point3 &p_first_vector, const Point3 &p_second_vector)
    {
        return std::inner_product(p_first_vector.begin(), p_first_vector.end(), p_second_vector.begin(), 0.);
    }
    static Point3 unit(Point3 p_direction)
    {
        const auto length = std::sqrt(dot_product(p_direction, p_direction));
        for (auto &component : p_direction)
            component /= length;
        return p_direction;
    }

    std::optional<AxialChart> select_axial_chart(const SurfaceSnapshot &p_geometry)
    {
        std::array<Point3, 3> moment{};
        for (const auto &reference_node : p_geometry.m_reference_nodes)
            for (int row_axis = 0; row_axis < 3; ++row_axis)
                for (int column_axis = 0; column_axis < 3; ++column_axis)
                    moment[row_axis][column_axis] += reference_node[row_axis] * reference_node[column_axis] /
                                                     p_geometry.m_reference_nodes.size();
        int axis = 0;
        for (int diagonal_axis = 1; diagonal_axis < 3; ++diagonal_axis)
            if (moment[diagonal_axis][diagonal_axis] > moment[axis][axis])
                axis = diagonal_axis;
        Point3 direction{};
        direction[axis] = 1;
        for (int power_iteration = 0; power_iteration < 32; ++power_iteration)
            direction = unit({dot_product(moment[0], direction), dot_product(moment[1], direction),
                              dot_product(moment[2], direction)});
        if (dot_product(direction, {dot_product(moment[0], direction), dot_product(moment[1], direction),
                                    dot_product(moment[2], direction)}) < .68)
            return {};
        std::array<Point3, 2> poles{};
        std::array<double, 2> radii{};
        for (int side = 0; side < 2; ++side)
        {
            std::vector<double> scales;
            for (std::size_t node_index = 0; node_index < p_geometry.m_reference_nodes.size(); ++node_index)
                if ((dot_product(direction, p_geometry.m_reference_nodes[node_index]) < 0) == bool(side))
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
                if ((dot_product(direction, reference_node) < 0) != bool(side))
                    continue;
                const double weight = std::pow(smallest / p_geometry.m_thresholds[node_index], 2);
                for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis)
                    poles[side][coordinate_axis] += weight * reference_node[coordinate_axis];
            }
            poles[side] = unit(poles[side]);
            radii[side] = std::min(.25, 2 * smallest);
        }
        const auto north = poles[0], south = poles[1];
        const double cosine = dot_product(north, south);
        if (cosine >= 0)
            return {};
        Point3 tangent = south;
        for (int node_index = 0; node_index < 3; ++node_index)
            tangent[node_index] -= cosine * north[node_index];
        if (dot_product(tangent, tangent) < 1e-24)
        {
            axis = std::min_element(north.begin(), north.end(),
                                    [](double p_first_component, double p_second_component) {
                                        return std::abs(p_first_component) < std::abs(p_second_component);
                                    }) -
                   north.begin();
            for (int node_index = 0; node_index < 3; ++node_index)
                tangent[node_index] = (node_index == axis) - north[node_index] * north[axis];
        }
        tangent = unit(tangent);
        Point3 bitangent{};
        for (int node_index = 0; node_index < 3; ++node_index)
            bitangent[node_index] = north[(node_index + 1) % 3] * tangent[(node_index + 2) % 3] -
                                    north[(node_index + 2) % 3] * tangent[(node_index + 1) % 3];
        return AxialChart{north,    tangent, bitangent, dot_product(south, tangent) / (1 - cosine),
                          radii[0], radii[1]};
    }

    Point3 to_cube(const Point3 &p_reference_point, const std::optional<AxialChart> &p_chart)
    {
        if (!p_chart)
        {
            const auto scale = std::max(
                {std::abs(p_reference_point[0]), std::abs(p_reference_point[1]), std::abs(p_reference_point[2])});
            return {p_reference_point[0] / scale, p_reference_point[1] / scale, p_reference_point[2] / scale};
        }
        const auto &axial_frame = *p_chart;
        using Complex = std::complex<double>;
        const Complex lateral_coordinate{dot_product(p_reference_point, axial_frame.m_tangent),
                                         dot_product(p_reference_point, axial_frame.m_bitangent)};
        const double axial_coordinate = dot_product(p_reference_point, axial_frame.m_north);
        const Complex chart_numerator =
            axial_coordinate >= 0 ? lateral_coordinate : Complex(1 - axial_coordinate);
        const Complex chart_denominator =
            (axial_coordinate >= 0 ? Complex(1 + axial_coordinate) : std::conj(lateral_coordinate)) -
            axial_frame.m_inverse_pole * chart_numerator;
        const auto scaled_chart_coordinate = chart_numerator * std::conj(chart_denominator);
        const auto scale =
            std::max(std::abs(scaled_chart_coordinate.real()), std::abs(scaled_chart_coordinate.imag()));
        if (std::abs(chart_denominator) > 0 && scale <= axial_frame.m_north_radius * std::norm(chart_denominator))
        {
            const auto chart_coordinate = chart_numerator / chart_denominator / axial_frame.m_north_radius;
            return {chart_coordinate.real(), chart_coordinate.imag(), 1};
        }
        if (std::abs(chart_numerator) > 0 && scale <= axial_frame.m_south_radius * std::norm(chart_numerator))
        {
            const auto chart_coordinate =
                std::conj(chart_denominator / chart_numerator) / axial_frame.m_south_radius;
            return {chart_coordinate.real(), chart_coordinate.imag(), -1};
        }
        const auto chart_coordinate = chart_numerator / chart_denominator,
                   ray = chart_coordinate /
                         std::max(std::abs(chart_coordinate.real()), std::abs(chart_coordinate.imag()));
        const double lower_log_radius = -std::log(axial_frame.m_south_radius * std::abs(ray)),
                     upper_log_radius = std::log(axial_frame.m_north_radius * std::abs(ray));
        return {ray.real(), ray.imag(),
                2 * (std::log(std::abs(chart_coordinate)) - lower_log_radius) /
                        (upper_log_radius - lower_log_radius) -
                    1};
    }

    Point3 from_cube(const Point3 &p_cube, const std::optional<AxialChart> &p_chart)
    {
        if (!p_chart)
            return unit(p_cube);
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
            chart_numerator =
                std::exp(axial_fraction * std::log(axial_frame.m_north_radius * face_radius) -
                         (1 - axial_fraction) * std::log(axial_frame.m_south_radius * face_radius)) *
                face_coordinate / face_radius;
        }
        chart_denominator += axial_frame.m_inverse_pole * chart_numerator;
        const auto lateral = 2. * chart_numerator * std::conj(chart_denominator);
        Point3 reference_point{};
        for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis)
            reference_point[coordinate_axis] = ((std::norm(chart_denominator) - std::norm(chart_numerator)) *
                                                    axial_frame.m_north[coordinate_axis] +
                                                lateral.real() * axial_frame.m_tangent[coordinate_axis] +
                                                lateral.imag() * axial_frame.m_bitangent[coordinate_axis]) /
                                               (std::norm(chart_denominator) + std::norm(chart_numerator));
        return reference_point;
    }

    std::array<int, 2> face_axes(Index p_face)
    {
        std::array<int, 2> axes{(p_face / 2 + 1) % 3, (p_face / 2 + 2) % 3};
        if (p_face % 2)
            std::swap(axes[0], axes[1]);
        return axes;
    }
    Point3 cube_site(Index p_face, double p_u_parameter, double p_v_parameter)
    {
        Point3 cube_point{};
        const auto [u_axis, v_axis] = face_axes(p_face);
        cube_point[p_face / 2] = p_face % 2 ? -1. : 1.;
        cube_point[u_axis] = 2 * p_u_parameter - 1;
        cube_point[v_axis] = 2 * p_v_parameter - 1;
        return cube_point;
    }

    // Distinct breaks include each clamped endpoint once.
    static double knot(std::span<const double> p_breaks, int p_knot_index)
    {
        return p_breaks[std::clamp(p_knot_index - 3, 0, static_cast<int>(p_breaks.size()) - 1)];
    }
    std::vector<double> spline_sites(std::span<const double> p_breaks)
    {
        std::vector<double> sites(p_breaks.size() + 2);
        for (int knot_index = 0; knot_index < static_cast<int>(sites.size()); ++knot_index)
            sites[knot_index] =
                (knot(p_breaks, knot_index + 1) + knot(p_breaks, knot_index + 2) + knot(p_breaks, knot_index + 3)) /
                3.;
        return sites;
    }

    // Four nonzero Cox-de Boor basis functions and their first derivatives.
    static CubicBasis cubic(std::span<const double> p_breaks, double p_parameter)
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
                const auto start = knot(p_breaks, first + 4 + basis_index - degree),
                           end = knot(p_breaks, first + 4 + basis_index);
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
    static std::vector<Point3> solve_axis(std::span<const double> p_breaks, std::vector<Point3> p_values,
                                          int p_stride, int p_lines)
    {
        const auto sites = spline_sites(p_breaks);
        const int site_count = static_cast<int>(sites.size());
        std::vector<std::array<double, 7>> band(site_count);
        for (int pivot_row = 0; pivot_row < site_count; ++pivot_row)
        {
            const auto [start, basis_values, basis_derivatives] = cubic(p_breaks, sites[pivot_row]);
            for (int basis_index = 0; basis_index < 4; ++basis_index)
                band[pivot_row][start + basis_index - pivot_row + 3] = basis_values[basis_index];
        }
        for (int pivot_row = 0; pivot_row < site_count; ++pivot_row)
            for (int band_row = pivot_row + 1; band_row < std::min(pivot_row + 4, site_count); ++band_row)
            {
                auto &factor = band[band_row][pivot_row - band_row + 3];
                factor /= band[pivot_row][3];
                for (int band_column = pivot_row + 1; band_column < std::min(pivot_row + 4, site_count);
                     ++band_column)
                    band[band_row][band_column - band_row + 3] -=
                        factor * band[pivot_row][band_column - pivot_row + 3];
            }
        for (int line_index = 0; line_index < p_lines; ++line_index)
        {
            const int base = p_stride == 1 ? line_index * site_count : line_index;
            const auto row = [&](int p_site_index) -> Point3 & { return p_values[base + p_site_index * p_stride]; };
            for (int site_index = 0; site_index < site_count; ++site_index)
                for (int neighbor_column = std::max(0, site_index - 3); neighbor_column < site_index;
                     ++neighbor_column)
                    for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis)
                        row(site_index)[coordinate_axis] -= band[site_index][neighbor_column - site_index + 3] *
                                                            row(neighbor_column)[coordinate_axis];
            for (int site_index = site_count - 1; site_index >= 0; --site_index)
            {
                for (int neighbor_column = site_index + 1;
                     neighbor_column < std::min(site_index + 4, site_count); ++neighbor_column)
                    for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis)
                        row(site_index)[coordinate_axis] -= band[site_index][neighbor_column - site_index + 3] *
                                                            row(neighbor_column)[coordinate_axis];
                for (auto &coordinate : row(site_index))
                    coordinate /= band[site_index][3];
            }
        }
        return p_values;
    }

    std::vector<Point3> interpolate_grid(std::span<const double> p_u_breaks, std::span<const double> p_v_breaks,
                                         std::vector<Point3> p_samples)
    {
        const int v_site_count = static_cast<int>(p_v_breaks.size() + 2);
        return solve_axis(p_v_breaks, solve_axis(p_u_breaks, std::move(p_samples), v_site_count, v_site_count), 1,
                          static_cast<int>(p_u_breaks.size() + 2));
    }
    PatchEvaluation evaluate_patch(const SplinePatch &p_patch, double p_u_parameter, double p_v_parameter)
    {
        const auto [u_start_index, u_basis_values, u_basis_derivatives] = cubic(p_patch.m_u_breaks, p_u_parameter);
        const auto [v_start_index, v_basis_values, v_basis_derivatives] = cubic(p_patch.m_v_breaks, p_v_parameter);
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
                    result.m_tangent_u[coordinate_axis] += u_basis_derivatives[u_basis_index] *
                                                         v_basis_values[v_basis_index] * pole[coordinate_axis];
                    result.m_tangent_v[coordinate_axis] += u_basis_values[u_basis_index] *
                                                         v_basis_derivatives[v_basis_index] *
                                                         pole[coordinate_axis];
                }
            }
        return result;
    }
} // namespace cpgeo::detail
