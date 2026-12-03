#include "detail/surface_reconstructor.h"
#include "detail/surface_symmetry.h"
#include <numbers>
#include "utils/triangulation.h"
#include "utils/sphere_frame.h"
#include "utils/conjugate_gradient.h"
#include "types/numerical_error.h"
#include "runtime.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <condition_variable>
#include <deque>
#include <map>
#include <mutex>
#include <numeric>
#include <set>
#include <thread>

namespace cpgeo::detail
{
    Point3 SurfaceReconstructor::normalize_chart_axis(Point3 p_direction)
    {
        const double norm = std::hypot(p_direction[0], p_direction[1], p_direction[2]);
        for (auto &component : p_direction)
            component /= norm;
        return p_direction;
    }

    SphereFrame SurfaceReconstructor::choose_patch_frame(const std::span<const Point3> p_movable_vertices)
    {
        Point3 opposite_center{}, pole{};
        for (const auto &reference_point : p_movable_vertices)
            for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis)
                opposite_center[coordinate_axis] -= reference_point[coordinate_axis];
        double best = -1;
        const auto consider = [&](const Point3 &p_axis)
        {
            if (std::hypot(p_axis[0], p_axis[1], p_axis[2]) < 1e-12)
                return;
            const auto candidate = normalize_chart_axis(p_axis);
            double margin = 2;
            for (const auto &reference_point : p_movable_vertices)
                margin =
                    std::min(margin, 1. - std::inner_product(reference_point.begin(), reference_point.end(),
                                                             candidate.begin(), 0.));
            if (margin > best)
            {
                pole = candidate;
                best = margin;
            }
        };
        consider(opposite_center);
        for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis)
        {
            Point3 axis{};
            axis[coordinate_axis] = 1;
            consider(axis);
            axis[coordinate_axis] = -1;
            consider(axis);
        }
        consider({1, 1, 1});
        const auto least_aligned_component =
            std::min_element(pole.begin(), pole.end(), [](double p_first_component, double p_second_component)
                             { return std::abs(p_first_component) < std::abs(p_second_component); });
        const auto coordinate_axis = std::size_t(least_aligned_component - pole.begin());
        Point3 transverse{};
        transverse[(coordinate_axis + 1) % 3] = -pole[(coordinate_axis + 2) % 3];
        transverse[(coordinate_axis + 2) % 3] = pole[(coordinate_axis + 1) % 3];
        const auto tangent = normalize_chart_axis(transverse);
        return {tangent,
                {pole[1] * tangent[2] - pole[2] * tangent[1], pole[2] * tangent[0] - pole[0] * tangent[2],
                 pole[0] * tangent[1] - pole[1] * tangent[0]},
                pole};
    }

    double SurfaceReconstructor::spline_dot_product(const Point3 &p_first_vector, const Point3 &p_second_vector)
    {
        return std::inner_product(p_first_vector.begin(), p_first_vector.end(), p_second_vector.begin(), 0.);
    }
    Point3 SurfaceReconstructor::normalize_spline_direction(Point3 p_direction)
    {
        const auto length = std::sqrt(spline_dot_product(p_direction, p_direction));
        for (auto &component : p_direction)
            component /= length;
        return p_direction;
    }

    std::optional<AxialChart> SurfaceReconstructor::select_axial_chart(const SurfaceSnapshot &p_geometry)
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
            direction = normalize_spline_direction({spline_dot_product(moment[0], direction), spline_dot_product(moment[1], direction),
                                                    spline_dot_product(moment[2], direction)});
        if (spline_dot_product(direction, {spline_dot_product(moment[0], direction), spline_dot_product(moment[1], direction),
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
                                    [](double p_first_component, double p_second_component)
                                    {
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
        return AxialChart{north, tangent, bitangent, spline_dot_product(south, tangent) / (1 - cosine),
                          radii[0], radii[1]};
    }

    Point3 SurfaceReconstructor::to_cube(const Point3 &p_reference_point, const std::optional<AxialChart> &p_chart)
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

    Point3 SurfaceReconstructor::from_cube(const Point3 &p_cube, const std::optional<AxialChart> &p_chart)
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

    std::array<int, 2> SurfaceReconstructor::face_axes(Index p_face)
    {
        std::array<int, 2> axes{(p_face / 2 + 1) % 3, (p_face / 2 + 2) % 3};
        if (p_face % 2)
            std::swap(axes[0], axes[1]);
        return axes;
    }
    Point3 SurfaceReconstructor::cube_site(Index p_face, double p_u_parameter, double p_v_parameter)
    {
        Point3 cube_point{};
        const auto [u_axis, v_axis] = face_axes(p_face);
        cube_point[p_face / 2] = p_face % 2 ? -1. : 1.;
        cube_point[u_axis] = 2 * p_u_parameter - 1;
        cube_point[v_axis] = 2 * p_v_parameter - 1;
        return cube_point;
    }

    // Distinct breaks include each clamped endpoint once.
    double SurfaceReconstructor::spline_knot(std::span<const double> p_breaks, int p_knot_index)
    {
        return p_breaks[std::clamp(p_knot_index - 3, 0, static_cast<int>(p_breaks.size()) - 1)];
    }
    std::vector<double> SurfaceReconstructor::spline_sites(std::span<const double> p_breaks)
    {
        std::vector<double> sites(p_breaks.size() + 2);
        for (int knot_index = 0; knot_index < static_cast<int>(sites.size()); ++knot_index)
            sites[knot_index] =
                (spline_knot(p_breaks, knot_index + 1) + spline_knot(p_breaks, knot_index + 2) + spline_knot(p_breaks, knot_index + 3)) /
                3.;
        return sites;
    }

    // Four nonzero Cox-de Boor basis functions and their first derivatives.
    SurfaceReconstructor::CubicBasis SurfaceReconstructor::evaluate_cubic_basis(std::span<const double> p_breaks, double p_parameter)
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
    std::vector<Point3> SurfaceReconstructor::solve_spline_axis(std::span<const double> p_breaks, std::vector<Point3> p_values,
                                                                int p_stride, int p_lines)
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
                for (int band_column = pivot_row + 1; band_column < std::min(pivot_row + 4, site_count);
                     ++band_column)
                    band[band_row][band_column - band_row + 3] -=
                        factor * band[pivot_row][band_column - pivot_row + 3];
            }
        for (int line_index = 0; line_index < p_lines; ++line_index)
        {
            const int base = p_stride == 1 ? line_index * site_count : line_index;
            const auto row = [&](int p_site_index) -> Point3 &
            { return p_values[base + p_site_index * p_stride]; };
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

    SurfaceReconstructor::PatchEvaluation SurfaceReconstructor::evaluate_patch(const SplinePatch &p_patch, double p_u_parameter, double p_v_parameter)
    {
        const auto [u_start_index, u_basis_values, u_basis_derivatives] = evaluate_cubic_basis(p_patch.m_u_breaks, p_u_parameter);
        const auto [v_start_index, v_basis_values, v_basis_derivatives] = evaluate_cubic_basis(p_patch.m_v_breaks, p_v_parameter);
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

    SurfaceReconstructor::SurfaceReconstructor(const SurfaceBuilder &p_builder, const SurfaceMapper &p_mapper)
        : m_builder(p_builder), m_mapper(p_mapper)
    {
    }

    // Signed tetrahedral contribution relative to the sphere centre, multiplied by six.
    static double signed_sixfold_volume(const Point3 &p_first_point, const Point3 &p_second_point,
                                        const Point3 &p_third_point)
    {
        return p_first_point[0] * (p_second_point[1] * p_third_point[2] - p_second_point[2] * p_third_point[1]) +
               p_first_point[1] * (p_second_point[2] * p_third_point[0] - p_second_point[0] * p_third_point[2]) +
               p_first_point[2] * (p_second_point[0] * p_third_point[1] - p_second_point[1] * p_third_point[0]);
    }

    // Visits a closed one-ring in oriented half-edge order.
    template <class Function>
    static void visit_ring(const HalfEdgeMesh &p_mesh, Index p_vertex_index, Function p_visit)
    {
        const auto first = p_mesh.outgoing(p_vertex_index);
        auto edge = first;
        do
        {
            p_visit(p_mesh.origin(p_mesh.next(edge)), edge / 3);
            edge = p_mesh.next(p_mesh.twin(edge));
        } while (edge != first);
    }

    std::vector<SurfaceReconstructor::SeedEdge> SurfaceReconstructor::rank_seed_edges(
        const TriangleMesh &p_mesh, std::span<const Point3> p_positions, double p_size, std::size_t p_fixed)
    {
        std::vector<SeedEdge> candidates;
        for (const auto &face : p_mesh.m_topology.triangles())
            for (int corner_index = 0; corner_index < 3; ++corner_index)
            {
                const auto edge_start = face[corner_index], edge_end = face[(corner_index + 1) % 3];
                if (edge_start >= edge_end || std::size_t(edge_end) < p_fixed)
                    continue;
                const double length =
                    std::hypot(p_positions[edge_start][0] - p_positions[edge_end][0],
                               p_positions[edge_start][1] - p_positions[edge_end][1],
                               p_positions[edge_start][2] - p_positions[edge_end][2]);
                if (length < p_size * .5 && std::size_t(edge_start) >= p_fixed)
                    candidates.emplace_back(length, edge_start, edge_end);
                else if (length > p_size * 1.5)
                    candidates.emplace_back(-length, edge_start, edge_end);
            }
        std::sort(candidates.begin(), candidates.end(),
                  [](const SeedEdge &p_edge_start, const SeedEdge &p_edge_end)
                  {
                      const bool collapse_a = std::get<0>(p_edge_start) >= 0,
                                 collapse_b = std::get<0>(p_edge_end) >= 0;
                      return collapse_a != collapse_b ? collapse_a : p_edge_start < p_edge_end;
                  });
        return candidates;
    }

    SurfaceReconstructor::DensityChange SurfaceReconstructor::apply_seed_edits(
        TriangleMesh &p_mesh, std::span<const SeedEdge> p_candidates)
    {
        using Edge = std::pair<Index, Index>;
        auto &topology = p_mesh.m_topology;
        std::vector<bool> locked(p_mesh.m_vertices.size());
        std::vector<Index> collapse(p_mesh.m_vertices.size(), -1);
        std::map<Edge, Index> midpoints;
        bool changed = false;
        for (const auto &[edge_priority, edge_start, edge_end] : p_candidates)
        {
            if (locked[edge_start] || locked[edge_end])
                continue;
            Point3 reference_midpoint{};
            for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis)
                reference_midpoint[coordinate_axis] =
                    p_mesh.m_vertices[edge_start][coordinate_axis] + p_mesh.m_vertices[edge_end][coordinate_axis];
            const auto norm =
                std::hypot(reference_midpoint[0], reference_midpoint[1], reference_midpoint[2]);
            if (norm < 1e-12)
                continue;
            for (auto &coordinate : reference_midpoint)
                coordinate /= norm;
            if (edge_priority >= 0)
            {
                std::set<Index> neighbors;
                bool valid = true;
                int common = 0, degree = 0;
                for (const auto edge_endpoint : {edge_start, edge_end})
                    visit_ring(topology, edge_endpoint, [&](Index p_neighbor_vertex, Index p_incident_face)
                               {
                        if (edge_endpoint == edge_start)
                            neighbors.insert(p_neighbor_vertex);
                        else
                        {
                            common += neighbors.contains(p_neighbor_vertex);
                            ++degree;
                        }
                        const auto &triangle = p_mesh.m_topology.triangles()[p_incident_face];
                        if (std::find(triangle.begin(), triangle.end(), edge_start) != triangle.end() &&
                            std::find(triangle.begin(), triangle.end(), edge_end) != triangle.end())
                            return;
                        const int endpoint_corner =
                            std::find(triangle.begin(), triangle.end(), edge_endpoint) - triangle.begin();
                        valid &= signed_sixfold_volume(
                                     reference_midpoint, p_mesh.m_vertices[triangle[(endpoint_corner + 1) % 3]],
                                     p_mesh.m_vertices[triangle[(endpoint_corner + 2) % 3]]) > 0; });
                if (!valid || common != 2 || (neighbors.size() == 3 && degree == 3))
                    continue;
                for (const auto edge_endpoint : {edge_start, edge_end})
                    visit_ring(topology, edge_endpoint, [&](Index p_neighbor_vertex, Index)
                               { locked[p_neighbor_vertex] = true; });
                collapse[edge_end] = edge_start;
                p_mesh.m_vertices[edge_start] = reference_midpoint;
            }
            else
            {
                midpoints[{edge_start, edge_end}] = static_cast<Index>(p_mesh.m_vertices.size());
                p_mesh.m_vertices.push_back(reference_midpoint);
            }
            locked[edge_start] = locked[edge_end] = true;
            changed = true;
        }
        if (!changed)
            return DensityChange::none;
        std::vector<std::array<Index, 3>> edge_splits;
        for (const auto &[edge, midpoint] : midpoints)
            edge_splits.push_back({edge.first, edge.second, midpoint});
        std::vector<Index> next(p_mesh.m_vertices.size());
        Index kept = 0;
        for (std::size_t vertex_index = 0; vertex_index < p_mesh.m_vertices.size(); ++vertex_index)
            if (vertex_index >= collapse.size() || collapse[vertex_index] < 0)
            {
                next[vertex_index] = kept;
                p_mesh.m_vertices[kept++] = p_mesh.m_vertices[vertex_index];
            }
        p_mesh.m_vertices.resize(kept);
        topology.remesh_edges(edge_splits, collapse, next, p_mesh.m_vertices.size());
        return midpoints.empty() ? DensityChange::collapsed : DensityChange::split;
    }

    void SurfaceReconstructor::adapt_seed_density(const SurfaceState &p_state, TriangleMesh &p_mesh,
                                                  double p_size, std::size_t p_fixed) const
    {
        for (int split_rounds = 0;;)
        {
            const auto positions = m_mapper.evaluate_reference(p_state, p_mesh.m_vertices).m_positions;
            utils::optimize_edge_flips(positions, p_mesh.m_topology, 100, p_mesh.m_vertices,
                                       p_fixed, {.m_target_edge_length = p_size});
            if (split_rounds == 10)
                break;
            const auto edges = rank_seed_edges(p_mesh, positions, p_size, p_fixed);
            const auto change = apply_seed_edits(p_mesh, edges);
            if (change == DensityChange::none)
                break;
            if (change == DensityChange::split)
                ++split_rounds;
        }
    }

    std::vector<SurfaceReconstructor::SmoothingPatch> SurfaceReconstructor::build_smoothing_patches(std::span<const Point3> p_points,
                                                                                                    const HalfEdgeMesh &p_mesh,
                                                                                                    std::size_t p_fixed)
    {
        std::array<std::vector<Index>, 6> roots;
        for (std::size_t vertex_index = p_fixed; vertex_index < p_points.size(); ++vertex_index)
        {
            const auto &reference_point = p_points[vertex_index];
            const int axis = std::max_element(reference_point.begin(), reference_point.end(),
                                              [](double p_first_component, double p_second_component)
                                              {
                                                  return std::abs(p_first_component) < std::abs(p_second_component);
                                              }) -
                             reference_point.begin();
            roots[2 * axis + (reference_point[axis] < 0)].push_back(static_cast<Index>(vertex_index));
        }
        std::vector<SmoothingPatch> patches;
        std::vector<Index> index(p_points.size(), -1), uses(p_mesh.triangles().size());
        for (int face = 0; face < 6; ++face)
        {
            const auto split = [&](auto &&p_self, std::span<Index> p_core, int p_split_axis) -> void
            {
                if (p_core.empty())
                    return;
                if (p_core.size() > 64)
                {
                    const auto half = p_core.size() / 2;
                    const auto coordinate = [&](Index p_vertex_index)
                    {
                        return p_points[p_vertex_index][(face / 2 + 1 + p_split_axis) % 3] /
                               std::abs(p_points[p_vertex_index][face / 2]);
                    };
                    std::nth_element(p_core.begin(), p_core.begin() + half, p_core.end(),
                                     [&](Index p_first_vertex, Index p_second_vertex)
                                     {
                                         return std::pair{coordinate(p_first_vertex), p_first_vertex} <
                                                std::pair{coordinate(p_second_vertex), p_second_vertex};
                                     });
                    p_self(p_self, p_core.first(half), 1 - p_split_axis);
                    p_self(p_self, p_core.subspan(half), 1 - p_split_axis);
                    return;
                }
                auto &patch = patches.emplace_back();
                const auto add_patch_vertex = [&](Index p_vertex_index)
                {
                    if (index[p_vertex_index] < 0)
                    {
                        index[p_vertex_index] = static_cast<Index>(patch.m_vertex_indices.size());
                        patch.m_vertex_indices.push_back(p_vertex_index);
                    }
                };
                for (auto vertex_index : p_core)
                    add_patch_vertex(vertex_index);
                std::size_t start = 0;
                for (int ring = 0; ring < 2; ++ring)
                {
                    const auto ring_end = patch.m_vertex_indices.size();
                    for (auto patch_vertex_index = start; patch_vertex_index < ring_end; ++patch_vertex_index)
                        visit_ring(p_mesh, patch.m_vertex_indices[patch_vertex_index],
                                   [&](Index p_vertex_index, Index)
                                   {
                                       if (std::size_t(p_vertex_index) >= p_fixed)
                                           add_patch_vertex(p_vertex_index);
                                   });
                    start = ring_end;
                }
                patch.m_active_count = patch.m_vertex_indices.size();
                for (Index patch_vertex_index = 0; std::size_t(patch_vertex_index) < patch.m_active_count;
                     ++patch_vertex_index)
                    visit_ring(p_mesh, patch.m_vertex_indices[patch_vertex_index], [&](Index p_vertex_index, Index)
                               {
                        add_patch_vertex(p_vertex_index);
                        if (index[p_vertex_index] > patch_vertex_index)
                            patch.m_edges.push_back({patch_vertex_index, index[p_vertex_index]}); });
                for (Index patch_vertex_index = 0; std::size_t(patch_vertex_index) < patch.m_active_count;
                     ++patch_vertex_index)
                    visit_ring(p_mesh, patch.m_vertex_indices[patch_vertex_index],
                               [&](Index, Index p_source_face_index)
                               {
                                   auto local_triangle = p_mesh.triangles()[p_source_face_index];
                                   for (auto &vertex_index : local_triangle)
                                       vertex_index = index[vertex_index];
                                   if (*std::min_element(local_triangle.begin(), local_triangle.end()) ==
                                       patch_vertex_index)
                                   {
                                       patch.m_faces.push_back(local_triangle);
                                       patch.m_source_faces.push_back(p_source_face_index);
                                       ++uses[p_source_face_index];
                                   }
                               });
                for (auto vertex_index : patch.m_vertex_indices)
                    index[vertex_index] = -1;
            };
            split(split, roots[face], 0);
        }
        for (auto &patch : patches)
            for (auto source_face_index : patch.m_source_faces)
            {
                const auto &triangle = p_mesh.triangles()[source_face_index];
                patch.m_volume_budget6 += .05 *
                                          std::abs(signed_sixfold_volume(p_points[triangle[0]], p_points[triangle[1]],
                                                                         p_points[triangle[2]])) /
                                          uses[source_face_index];
            }
        return patches;
    }

    std::vector<Point3> SurfaceReconstructor::smooth_patch(const SurfaceState &p_state,
                                                           const SmoothingPatch &p_patch,
                                                           std::vector<Point3> p_local) const
    {
        const auto active_vertex_count = p_patch.m_active_count;
        const auto frame = choose_patch_frame(std::span(p_local).first(active_vertex_count));
        const auto volume = [&](const auto &p_points)
        {
            double sum = 0;
            for (const auto &triangle : p_patch.m_faces)
            {
                const auto face_volume =
                    signed_sixfold_volume(p_points[triangle[0]], p_points[triangle[1]], p_points[triangle[2]]);
                if (!(face_volume > 0))
                    return -1.;
                sum += face_volume;
            }
            return sum;
        };
        const double initial = volume(p_local), budget = std::min(.05 * initial, p_patch.m_volume_budget6);
        const auto energy = [&](const auto &p_physical_points)
        {
            double sum = 0;
            for (auto [first_vertex, second_vertex] : p_patch.m_edges)
            {
                double squared = 0;
                for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis)
                    squared += std::pow(p_physical_points[first_vertex][coordinate_axis] -
                                            p_physical_points[second_vertex][coordinate_axis],
                                        2);
                sum += squared * squared;
            }
            return sum;
        };
        auto positions = m_mapper.evaluate_reference(p_state, p_local).m_positions;
        double loss = energy(positions);
        for (int iteration = 0; iteration < 500; ++iteration)
        {
            const auto derivatives = m_mapper.evaluate_in_chart(
                p_state, std::span(p_local).first(active_vertex_count), frame, EvaluationOrder::second);
            std::vector<std::map<Index, double>> hessian(2 * active_vertex_count);
            std::vector<double> right_hand_side(2 * active_vertex_count), scale(2 * active_vertex_count, 1);
            for (auto [edge_start, edge_end] : p_patch.m_edges)
            {
                Point3 edge_vector{};
                for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis)
                    edge_vector[coordinate_axis] =
                        positions[edge_start][coordinate_axis] - positions[edge_end][coordinate_axis];
                const auto squared =
                    std::inner_product(edge_vector.begin(), edge_vector.end(), edge_vector.begin(), 0.);
                for (auto first_vertex : {edge_start, edge_end})
                    if (std::size_t(first_vertex) < active_vertex_count)
                        for (int first_parameter_axis = 0; first_parameter_axis < 2; ++first_parameter_axis)
                        {
                            const int row = 2 * first_vertex + first_parameter_axis;
                            for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis)
                            {
                                const double gradient_component = (first_vertex == edge_start ? 4 : -4) *
                                                                  squared * edge_vector[coordinate_axis];
                                right_hand_side[row] -=
                                    gradient_component *
                                    derivatives.m_first[first_vertex][coordinate_axis][first_parameter_axis];
                                for (int second_parameter_axis = 0; second_parameter_axis < 2;
                                     ++second_parameter_axis)
                                    hessian[row][2 * first_vertex + second_parameter_axis] +=
                                        gradient_component *
                                        derivatives.m_second[first_vertex][coordinate_axis][first_parameter_axis]
                                                            [second_parameter_axis];
                            }
                            for (auto second_vertex : {edge_start, edge_end})
                                if (std::size_t(second_vertex) < active_vertex_count)
                                    for (int second_parameter_axis = 0; second_parameter_axis < 2;
                                         ++second_parameter_axis)
                                    {
                                        double left = 0, right = 0, product = 0;
                                        for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis)
                                        {
                                            left +=
                                                edge_vector[coordinate_axis] *
                                                derivatives
                                                    .m_first[first_vertex][coordinate_axis][first_parameter_axis];
                                            right += edge_vector[coordinate_axis] *
                                                     derivatives.m_first[second_vertex][coordinate_axis]
                                                                        [second_parameter_axis];
                                            product += derivatives.m_first[first_vertex][coordinate_axis]
                                                                          [first_parameter_axis] *
                                                       derivatives.m_first[second_vertex][coordinate_axis]
                                                                          [second_parameter_axis];
                                        }
                                        hessian[row][2 * second_vertex + second_parameter_axis] +=
                                            (first_vertex == second_vertex ? 1 : -1) *
                                            (8 * left * right + 4 * squared * product);
                                    }
                        }
            }
            std::vector<std::size_t> offsets{0};
            std::vector<Index> columns;
            std::vector<double> values;
            for (std::size_t equation_index = 0; equation_index < 2 * active_vertex_count; ++equation_index)
                if (std::abs(hessian[equation_index][equation_index]) > 0)
                    scale[equation_index] = 1 / std::sqrt(std::abs(hessian[equation_index][equation_index]));
            for (std::size_t equation_index = 0; equation_index < 2 * active_vertex_count; ++equation_index)
            {
                for (auto [column_index, value] : hessian[equation_index])
                {
                    if (std::abs(value) < 1e-8)
                        continue;
                    columns.push_back(column_index);
                    values.push_back(value * scale[equation_index] * scale[column_index]);
                }
                offsets.push_back(values.size());
                right_hand_side[equation_index] *= scale[equation_index];
            }
            auto step =
                utils::conjugate_gradient({offsets, columns, values}, right_hand_side, {10000, 1e-6, 1e-20})
                    .m_solution;
            // Choose the descent sign of the scaled Newton direction.
            if (std::inner_product(step.begin(), step.end(), right_hand_side.begin(), 0.) < 0)
                for (auto &step_component : step)
                    step_component = -step_component;
            for (std::size_t equation_index = 0; equation_index < step.size(); ++equation_index)
                step[equation_index] *= scale[equation_index];
            if (std::inner_product(step.begin(), step.end(), step.begin(), 0.) < .01)
                break;
            std::vector<Point2> chart_coordinates;
            for (const auto &reference_point : std::span(p_local).first(active_vertex_count))
                chart_coordinates.push_back(utils::project_to_chart(reference_point, frame));
            bool accepted = false;
            auto trial = p_local;
            for (int backtrack_count = 0; backtrack_count < 30; ++backtrack_count)
            {
                const double step_scale = std::ldexp(1., -backtrack_count);
                for (std::size_t active_vertex_index = 0; active_vertex_index < active_vertex_count;
                     ++active_vertex_index)
                    trial[active_vertex_index] = utils::lift_from_chart(
                        {chart_coordinates[active_vertex_index][0] + step_scale * step[2 * active_vertex_index],
                         chart_coordinates[active_vertex_index][1] +
                             step_scale * step[2 * active_vertex_index + 1]},
                        frame);
                const auto trial_volume = volume(trial);
                if (trial_volume <= 0 || std::abs(trial_volume - initial) >= budget)
                    continue;
                const auto moved =
                    m_mapper.evaluate_reference(p_state, std::span(trial).first(active_vertex_count)).m_positions;
                std::copy(moved.begin(), moved.end(), positions.begin());
                const double next = energy(positions);
                if (next < loss)
                {
                    p_local.swap(trial);
                    loss = next;
                    accepted = true;
                    break;
                }
            }
            if (!accepted)
                break;
        }
        p_local.resize(active_vertex_count);
        return p_local;
    }

    std::vector<Point3> SurfaceReconstructor::run_patch_sweep(const SurfaceState &p_state,
                                                              std::span<const SmoothingPatch> p_patches,
                                                              std::vector<Point3> p_vertices) const
    {
        if (p_patches.empty())
            return p_vertices;
        std::vector<std::vector<Index>> readers(p_vertices.size()), successors(p_patches.size());
        std::vector<Index> writer(p_vertices.size(), -1), pending(p_patches.size());
        std::deque<Index> ready;
        for (Index patch_index = 0; std::size_t(patch_index) < p_patches.size(); ++patch_index)
        {
            std::set<Index> dependencies;
            const auto &patch = p_patches[patch_index];
            for (std::size_t local_vertex_index = 0; local_vertex_index < patch.m_vertex_indices.size();
                 ++local_vertex_index)
            {
                const auto source_vertex = patch.m_vertex_indices[local_vertex_index];
                if (writer[source_vertex] >= 0)
                    dependencies.insert(writer[source_vertex]);
                if (local_vertex_index < patch.m_active_count)
                {
                    dependencies.insert(readers[source_vertex].begin(), readers[source_vertex].end());
                    readers[source_vertex].clear();
                    writer[source_vertex] = patch_index;
                }
                else
                    readers[source_vertex].push_back(patch_index);
            }
            for (auto dependency_index : dependencies)
                successors[dependency_index].push_back(patch_index);
            pending[patch_index] = static_cast<Index>(dependencies.size());
            if (!pending[patch_index])
                ready.push_back(patch_index);
        }
        std::mutex mutex;
        std::condition_variable available;
        std::size_t remaining = p_patches.size();
        std::exception_ptr failure;
        const std::function<void()> worker = [&]
        {
            try
            {
                while (true)
                {
                    std::unique_lock lock(mutex);
                    available.wait(lock, [&]
                                   { return failure || !remaining || !ready.empty(); });
                    if (failure || !remaining)
                        return;
                    const auto patch_index = ready.front();
                    ready.pop_front();
                    const auto &patch = p_patches[patch_index];
                    std::vector<Point3> local;
                    for (auto source_vertex : patch.m_vertex_indices)
                        local.push_back(p_vertices[source_vertex]);
                    lock.unlock();
                    auto moved = smooth_patch(p_state, patch, std::move(local));
                    lock.lock();
                    for (std::size_t local_vertex_index = 0; local_vertex_index < moved.size();
                         ++local_vertex_index)
                        p_vertices[patch.m_vertex_indices[local_vertex_index]] = moved[local_vertex_index];
                    for (auto successor_index : successors[patch_index])
                        if (!--pending[successor_index])
                            ready.push_back(successor_index);
                    --remaining;
                    available.notify_all();
                }
            }
            catch (...)
            {
                std::lock_guard lock(mutex);
                failure = std::current_exception();
                available.notify_all();
            }
        };
        std::vector<std::thread> workers;
        const auto count = std::min(thread_budget(), p_patches.size());
        try
        {
            for (std::size_t worker_index = 1; worker_index < count; ++worker_index)
                workers.emplace_back(run_serially, std::cref(worker));
        }
        catch (...)
        {
            {
                const std::lock_guard lock(mutex);
                failure = std::current_exception();
            }
            available.notify_all();
        }
        run_serially(worker);
        for (auto &thread : workers)
            thread.join();
        if (failure)
            std::rethrow_exception(failure);
        return p_vertices;
    }

    TriangleMesh SurfaceReconstructor::sample_reference_mesh(const SurfaceState &p_state,
                                                             const SamplingOptions &p_options,
                                                             std::span<const Point3> p_seeds,
                                                             std::size_t p_fixed) const
    {
        const bool use_control_mesh = p_seeds.empty();
        if (use_control_mesh)
            p_seeds = p_state.m_geometry.m_reference_nodes;
        if (!(p_options.m_seed_size > 0) || !std::isfinite(p_options.m_seed_size) || p_fixed > p_seeds.size())
            throw std::invalid_argument("Invalid sampling options or fixed prefix");
        // The control knots already have a valid spherical triangulation. Reuse it
        // to avoid projecting clustered knots to an ill-conditioned planar mesh.
        auto topology = use_control_mesh ? p_state.m_geometry.m_control_mesh.m_topology
                                         : utils::triangulate_unit_sphere(p_seeds);
        TriangleMesh mesh{{p_seeds.begin(), p_seeds.end()}, std::move(topology)};
        refine_reference_mesh(p_state, p_options, mesh, p_fixed);
        return mesh;
    }

    void SurfaceReconstructor::refine_reference_mesh(const SurfaceState &p_state,
                                                     const SamplingOptions &p_options,
                                                     TriangleMesh &p_mesh, std::size_t p_fixed) const
    {
        adapt_seed_density(p_state, p_mesh, p_options.m_seed_size, p_fixed);
        for (std::size_t sweep_index = 0; sweep_index < p_options.m_smoothing_sweeps; ++sweep_index)
        {
            // Minimize patch energy on the current connectivity before scoring edge flips.
            const auto patches = build_smoothing_patches(p_mesh.m_vertices, p_mesh.m_topology, p_fixed);
            p_mesh.m_vertices = run_patch_sweep(p_state, patches, std::move(p_mesh.m_vertices));
            const auto positions = m_mapper.evaluate_reference(p_state, p_mesh.m_vertices).m_positions;
            utils::optimize_edge_flips(positions, p_mesh.m_topology, 10000, p_mesh.m_vertices, p_fixed,
                                       {.m_target_edge_length = p_options.m_seed_size});
        }
    }

    TriangleMesh SurfaceReconstructor::sample_mesh(const SurfaceState &p_state, const SamplingOptions &p_options,
                                                   std::span<const Point3> p_seeds, std::size_t p_fixed) const
    {
        auto mesh = sample_reference_mesh(p_state, p_options, p_seeds, p_fixed);
        mesh.m_vertices = m_mapper.evaluate_reference(p_state, mesh.m_vertices).m_positions;
        return mesh;
    }

    std::vector<Point3> SurfaceReconstructor::fit_control_points(const SurfaceState &p_candidate,
                                                                 const std::span<const Point3> p_fixed_targets,
                                                                 const double p_matching_alpha) const
    {
        const auto basis = m_mapper.basis_reference(p_candidate, p_candidate.m_geometry.m_reference_nodes);
        const auto &initial_controls = p_candidate.m_geometry.m_control_mesh.m_vertices;
        auto controls = initial_controls;
        const auto control_count = controls.size();
        for (int axis = 0; axis < 3; ++axis)
        {
            std::vector<double> delta(control_count), residual(control_count), gradient(control_count),
                direction(control_count), product(control_count);
            for (std::size_t control_index = 0; control_index < control_count; ++control_index)
            {
                const auto &target = control_index < p_fixed_targets.size() ? p_fixed_targets[control_index]
                                                                            : initial_controls[control_index];
                residual[control_index] = target[axis];
                for (auto basis_entry = basis.m_query_point_offsets[control_index];
                     basis_entry < basis.m_query_point_offsets[control_index + 1]; ++basis_entry)
                    residual[control_index] -=
                        basis.m_value[basis_entry] * controls[basis.m_control_indices[basis_entry]][axis];
            }
            const auto update = [&]
            {
                for (std::size_t control_index = 0; control_index < control_count; ++control_index)
                    gradient[control_index] = -p_matching_alpha * delta[control_index];
                for (std::size_t control_index = 0; control_index < control_count; ++control_index)
                    for (auto basis_entry = basis.m_query_point_offsets[control_index];
                         basis_entry < basis.m_query_point_offsets[control_index + 1]; ++basis_entry)
                        gradient[basis.m_control_indices[basis_entry]] +=
                            basis.m_value[basis_entry] * residual[control_index];
                std::fill_n(gradient.begin(), p_fixed_targets.size(), 0.);
                return std::inner_product(gradient.begin(), gradient.end(), gradient.begin(), 0.);
            };
            double norm = update();
            if (!std::isfinite(norm))
                throw NumericalError("Nonfinite control fitting gradient");
            const double target = norm * 1e-20;
            direction = gradient;
            for (std::size_t step = 0; norm > target; ++step)
            {
                if (step >= std::min(std::size_t(10000), 8 * control_count))
                    throw NumericalError("Control fitting failed to converge");
                double curvature = 0;
                for (std::size_t control_index = 0; control_index < control_count; ++control_index)
                {
                    double value = 0;
                    for (auto basis_entry = basis.m_query_point_offsets[control_index];
                         basis_entry < basis.m_query_point_offsets[control_index + 1]; ++basis_entry)
                        value += basis.m_value[basis_entry] * direction[basis.m_control_indices[basis_entry]];
                    product[control_index] = value;
                    curvature += value * value + p_matching_alpha * direction[control_index] * direction[control_index];
                }
                if (!(curvature > 0) || !std::isfinite(curvature))
                    throw NumericalError("Singular control fitting system");
                const double length = norm / curvature;
                for (std::size_t control_index = 0; control_index < control_count; ++control_index)
                {
                    delta[control_index] += length * direction[control_index];
                    residual[control_index] -= length * product[control_index];
                }
                const double next = update();
                if (!std::isfinite(next))
                    throw NumericalError("Nonfinite control fitting step");
                for (std::size_t control_index = 0; control_index < control_count; ++control_index)
                    direction[control_index] =
                        gradient[control_index] + (next / norm) * direction[control_index];
                norm = next;
            }
            for (std::size_t control_index = p_fixed_targets.size(); control_index < control_count; ++control_index)
                controls[control_index][axis] += delta[control_index];
        }
        return controls;
    }

    // Multiply the knot basis restricted to primary rows and orbit-constrained displacements,
    // or its transpose. Only free primary controls have columns in the reduced system.
    static std::vector<Point3> reduced_basis_product(const BasisValue &p_basis, const SymmetryMap &p_map,
                                                     std::span<const Index> p_columns, std::span<const Index> p_actions, std::span<const Point3> p_input,
                                                     std::size_t p_output_count, bool p_transpose)
    {
        std::vector<Point3> output(p_output_count);
        for (std::size_t row = 0; row < p_basis.query_count(); ++row)
            for (auto k = p_basis.m_query_point_offsets[row]; k < p_basis.m_query_point_offsets[row + 1]; ++k)
            {
                const Index vertex = p_basis.m_control_indices[k], column = p_columns[vertex];
                if (column < 0)
                    continue;
                const auto &r = p_map.m_transforms[p_actions[vertex]];
                const auto &x = p_input[p_transpose ? row : column];
                auto &y = output[p_transpose ? column : row];
                for (int i = 0; i < 3; ++i)
                    for (int j = 0; j < 3; ++j)
                        y[i] += p_basis.m_value[k] * r[p_transpose ? 4 * j + i : 4 * i + j] * x[j];
            }
        return output;
    }

    static double squared_norm(std::span<const Point3> p_rows)
    {
        double sum = 0.;
        for (const auto &row : p_rows)
            sum = std::inner_product(row.begin(), row.end(), row.begin(), sum);
        return sum;
    }

    struct PrimaryControls
    {
        std::vector<Index> actions, columns, free;
    };

    static PrimaryControls primary_controls(const SurfaceSnapshot &geometry)
    {
        const auto &mesh = geometry.m_control_mesh;
        const auto &map = geometry.m_symmetry;
        const auto count = mesh.m_vertices.size();
        PrimaryControls controls;
        auto &[actions, columns, free] = controls;
        std::vector<char> movable(count);
        actions.resize(count);
        columns.assign(count, -1);
        std::vector<Index> roots(count);
        for (const auto &[primary, image, action] : map.m_relations)
        {
            roots[image] = primary;
            actions[image] = action;
            if (action == 0)
                movable[primary] = std::size_t(primary) >= map.m_fixed_count;
        }
        // The strip and junction triangles define the newly stitched boundary.
        // Hold their controls in place during fitting.
        for (const auto &face : mesh.m_topology.triangles())
            if (actions[face[0]] != actions[face[1]] || actions[face[0]] != actions[face[2]])
                for (Index i : face)
                    movable[roots[i]] = false;
        for (const auto &[primary, image, action] : map.m_relations)
        {
            if (action == 0 && movable[primary])
            {
                columns[primary] = static_cast<Index>(free.size());
                free.push_back(primary);
            }
            columns[image] = columns[primary];
        }
        return controls;
    }

    static void move_primary_orbits(SurfaceSnapshot &geometry, std::span<const Index> free,
                                    std::span<const Point3> p_delta)
    {
        auto &mesh = geometry.m_control_mesh;
        const auto &map = geometry.m_symmetry;
        const auto original = mesh.m_vertices;
        for (int reduction = 0; reduction < 12; ++reduction)
        {
            const double step = std::ldexp(1., -reduction);
            for (std::size_t i = 0; i < free.size(); ++i)
                for (int d = 0; d < 3; ++d)
                    mesh.m_vertices[free[i]][d] = original[free[i]][d] + step * p_delta[i][d];
            map.copy_images(mesh.m_vertices);
            try
            {
                SurfaceSymmetry::validate_seams(mesh, 0);
                return;
            }
            catch (const NumericalError &)
            {
            }
        }
        mesh.m_vertices = original;
    }

    void SurfaceReconstructor::fit_primary(SurfaceState &p_candidate, double p_alpha) const
    {
        auto &geometry = p_candidate.m_geometry;
        const auto &mesh = geometry.m_control_mesh;
        const auto &map = geometry.m_symmetry;
        const auto controls = primary_controls(geometry);
        const auto &free = controls.free;
        if (free.empty())
            return;
        std::vector<Point3> queries;
        for (const auto &[primary, image, action] : map.m_relations)
            if (action == 0)
                queries.push_back(geometry.m_reference_nodes[primary]);

        // CGLS for min ||B R delta - residual||^2 + alpha ||delta||^2.
        const auto basis = m_mapper.basis_reference(p_candidate, queries);
        auto residual = m_mapper.evaluate_reference(p_candidate, queries).m_positions;
        const auto order = map.m_transforms.size();
        for (std::size_t row = 0; row < queries.size(); ++row)
            for (int d = 0; d < 3; ++d)
                residual[row][d] = mesh.m_vertices[map.m_relations[row * order][0]][d] - residual[row][d];
        std::vector<Point3> delta(free.size());
        auto gradient = reduced_basis_product(basis, map, controls.columns, controls.actions, residual, free.size(), true);
        auto direction = gradient;
        double norm = squared_norm(gradient);
        const double tolerance = norm * 1e-20;
        for (std::size_t step = 0; norm > tolerance; ++step)
        {
            if (step >= std::min(std::size_t{10000}, 24 * free.size()))
                throw NumericalError("Primary control fit failed to converge");
            const auto product = reduced_basis_product(basis, map, controls.columns, controls.actions, direction, queries.size(), false);
            const double curvature = squared_norm(product) + p_alpha * squared_norm(direction);
            if (!(curvature > 0.) || !std::isfinite(curvature))
                throw NumericalError("Singular primary control fit");
            const double length = norm / curvature;
            for (std::size_t i = 0; i < free.size(); ++i)
                for (int d = 0; d < 3; ++d)
                    delta[i][d] += length * direction[i][d];
            for (std::size_t i = 0; i < residual.size(); ++i)
                for (int d = 0; d < 3; ++d)
                    residual[i][d] -= length * product[i][d];
            gradient = reduced_basis_product(basis, map, controls.columns, controls.actions, residual, free.size(), true);
            for (std::size_t i = 0; i < free.size(); ++i)
                for (int d = 0; d < 3; ++d)
                    gradient[i][d] -= p_alpha * delta[i][d];
            const double next = squared_norm(gradient);
            if (!std::isfinite(next))
                throw NumericalError("Nonfinite primary control fit");
            for (std::size_t i = 0; i < free.size(); ++i)
                for (int d = 0; d < 3; ++d)
                    direction[i][d] = gradient[i][d] + next / norm * direction[i][d];
            norm = next;
        }
        move_primary_orbits(geometry, free, delta);
    }

    TriangleMesh SurfaceReconstructor::order_fixed_seeds(const SurfaceSnapshot &p_geometry)
    {
        const auto &fixed_indices = p_geometry.m_options.m_constraints.m_fixed_control_indices;
        std::vector<bool> fixed(p_geometry.m_reference_nodes.size());
        std::vector<Index> order(fixed.size());
        std::vector<Point3> seeds;
        for (Index fixed_index : fixed_indices)
        {
            if (fixed_index < 0 || std::size_t(fixed_index) >= fixed.size() || fixed[fixed_index])
                throw std::invalid_argument("Invalid fixed index");
            fixed[fixed_index] = true;
            order[fixed_index] = static_cast<Index>(seeds.size());
            seeds.push_back(p_geometry.m_reference_nodes[fixed_index]);
        }
        for (std::size_t control_index = 0; control_index < fixed.size(); ++control_index)
            if (!fixed[control_index])
            {
                order[control_index] = static_cast<Index>(seeds.size());
                seeds.push_back(p_geometry.m_reference_nodes[control_index]);
            }
        auto topology = p_geometry.m_control_mesh.m_topology;
        topology.remap_vertices(order, order.size());
        return {std::move(seeds), std::move(topology)};
    }

    SurfaceReconstructor::ReconstructionSample SurfaceReconstructor::sample_reconstruction_mesh(
        const SurfaceState &p_source, const SamplingOptions &p_sampling) const
    {
        const auto &geometry = p_source.m_geometry;
        const auto &fixed = geometry.m_options.m_constraints.m_fixed_control_indices;
        if (fixed.empty())
            return {.m_controls = {sample_mesh(p_source, p_sampling, geometry.m_reference_nodes, 0), {}},
                    .m_fixed_targets = {}};
        if (!(p_sampling.m_seed_size > 0) || !std::isfinite(p_sampling.m_seed_size))
            throw std::invalid_argument("Invalid sampling options");

        // Keep the original connectivity around prescribed controls during density adaptation.
        auto mesh = order_fixed_seeds(geometry);
        refine_reference_mesh(p_source, p_sampling, mesh, fixed.size());

        mesh.m_vertices = m_mapper.evaluate_reference(p_source, mesh.m_vertices).m_positions;
        std::vector<Point3> targets(mesh.m_vertices.begin(), mesh.m_vertices.begin() + fixed.size());
        for (std::size_t row = 0; row < fixed.size(); ++row)
            mesh.m_vertices[row] = geometry.m_control_mesh.m_vertices[fixed[row]];
        return {.m_controls = {std::move(mesh), {}}, .m_fixed_targets = std::move(targets)};
    }

    void SurfaceReconstructor::apply_sample_symmetry(SymmetricMesh &p_controls, const SymmetryGroup &p_constraints)
    {
        SurfaceSnapshot sampled;
        sampled.m_control_mesh = std::move(p_controls.m_mesh);
        auto stitched = SurfaceSymmetry{}.build_group(sampled, p_constraints);
        if (stitched.m_correspondence.m_fixed_count != p_constraints.m_fixed_control_indices.size())
            throw NumericalError("The cut removes an established fixed orbit");
        SurfaceSymmetry::validate_seams(stitched.m_mesh, 0);
        p_controls = std::move(stitched);
    }

    SurfaceState SurfaceReconstructor::reconstruct(const SurfaceState &p_source,
                                                   const ReconstructionOptions &p_options) const
    {
        if (p_options.m_fit_controls && (!(p_options.m_matching_alpha >= 0) || !std::isfinite(p_options.m_matching_alpha)))
            throw std::invalid_argument("Invalid matching regularization");

        // Sample the surface with the prescribed controls at the front of the mesh.
        auto sample = sample_reconstruction_mesh(p_source, p_options.m_sampling);
        auto &controls = sample.m_controls;
        auto settings = p_source.m_geometry.m_options;
        auto &fixed = settings.m_constraints.m_fixed_control_indices;
        std::iota(fixed.begin(), fixed.end(), 0);

        // Replicate and stitch the primary region for models with symmetry constraints.
        const bool symmetric = !settings.m_constraints.m_generators.empty();
        if (symmetric)
            apply_sample_symmetry(controls, settings.m_constraints);

        // Parameterize the sampled mesh, then rebuild its basis if the edge sweep changes connectivity.
        auto candidate = m_builder.build(std::move(controls.m_mesh), settings, std::move(controls.m_correspondence));
        auto &geometry = candidate.m_geometry;
        if (SurfaceSymmetry::optimize_reconstruction_edges(geometry, p_options.m_sampling.m_seed_size))
            candidate = m_builder.build(std::move(geometry.m_control_mesh), settings, std::move(geometry.m_symmetry));

        // Fit control positions on the final connectivity.
        if (p_options.m_fit_controls)
        {
            if (symmetric)
                fit_primary(candidate, p_options.m_matching_alpha);
            else
                geometry.m_control_mesh.m_vertices = fit_control_points(candidate, sample.m_fixed_targets, p_options.m_matching_alpha);
        }
        return candidate;
    }

} // namespace cpgeo::detail

namespace cpgeo::detail
{
    /// Splits all intersecting rectangles along a common cube coordinate.
    /// @param[in] p_tiles Current conforming partition.
    /// @param[in] p_axis Cube coordinate axis.
    /// @param[in] p_split_coordinate Root-coordinate position in [0,1].
    /// @return Updated partition with each node assigned to one child.
    std::vector<SurfaceReconstructor::SplineTile> SurfaceReconstructor::split_strip(std::vector<SplineTile> p_tiles, int p_axis,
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
            std::erase_if(p_tiles[tile_index].m_nodes, [&](const Point2 p_tile_node)
                          {
                if (p_tile_node[split_axis] < p_split_coordinate)
                    return false;
                upper.m_nodes.push_back(p_tile_node);
                return true; });
            p_tiles.push_back(std::move(upper));
        }
        return p_tiles;
    }

    std::vector<SurfaceReconstructor::SplineTile> SurfaceReconstructor::partition_spline_tiles(const SurfaceState &p_state,
                                                                                               const std::optional<AxialChart> &p_chart,
                                                                                               const FitOptions &p_options) const
    {
        std::vector<SplineTile> tiles;
        for (Index face = 0; face < 6; ++face)
            tiles.push_back({face, {0, 1, 0, 1}, {}});
        for (const auto &reference_node : p_state.m_geometry.m_reference_nodes)
        {
            const auto cube = to_cube(reference_node, p_chart);
            const int axis = std::max_element(cube.begin(), cube.end(),
                                              [](double p_first_component, double p_second_component)
                                              {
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
            const auto crowded = std::max_element(tiles.begin(), tiles.end(),
                                                  [](const auto &p_first_tile, const auto &p_second_tile)
                                                  {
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

    SplineFit SurfaceReconstructor::fit_spline_tiles(const SurfaceState &p_state, std::vector<SplineTile> p_tiles,
                                                     const std::optional<AxialChart> &p_chart,
                                                     const FitOptions &p_options) const
    {
        using Strip = std::tuple<int, double, double>;
        const auto strip = [](const SplineTile &p_tile, int p_parameter_axis) -> Strip
        {
            return {face_axes(p_tile.m_face)[p_parameter_axis], p_tile.m_bounds[2 * p_parameter_axis],
                    p_tile.m_bounds[2 * p_parameter_axis + 1]};
        };
        std::map<Strip, std::vector<double>> breaks;
        for (const auto &tile : p_tiles)
            for (int parameter_axis = 0; parameter_axis < 2; ++parameter_axis)
                breaks[strip(tile, parameter_axis)] = {0, 1};
        int normal_passes = 0;
        std::map<Strip, int> refinement_depth;
        for (;;)
        {
            SplineFit fit;
            fit.m_chart = p_chart;
            std::size_t samples = 0;
            double squared_sum = 0;
            std::optional<Strip> unresolved;
            std::map<Strip, std::set<double>> proposed, normal_refinements;
            std::map<Point3, Point3> seam_normals, seam_poles;
            for (const auto &tile : p_tiles)
            {
                SplinePatch patch;
                patch.m_root_face = tile.m_face;
                patch.m_bounds = tile.m_bounds;
                patch.m_source_node_count = tile.m_nodes.size();
                patch.m_u_breaks = breaks.at(strip(tile, 0));
                patch.m_v_breaks = breaks.at(strip(tile, 1));
                const auto cube = [&](double p_u_parameter, double p_v_parameter)
                {
                    return cube_site(tile.m_face, std::lerp(tile.m_bounds[0], tile.m_bounds[1], p_u_parameter),
                                     std::lerp(tile.m_bounds[2], tile.m_bounds[3], p_v_parameter));
                };
                const auto u_sites = spline_sites(patch.m_u_breaks), v_sites = spline_sites(patch.m_v_breaks);
                std::vector<Point3> input;
                for (double u_parameter : u_sites)
                    for (double v_parameter : v_sites)
                        input.push_back(from_cube(cube(u_parameter, v_parameter), p_chart));
                // The grid stores v sites contiguously. Solve along u first, then along v.
                const int v_count = static_cast<int>(v_sites.size());
                auto positions = m_mapper.evaluate_reference(p_state, input).m_positions;
                auto u_poles = solve_spline_axis(patch.m_u_breaks, std::move(positions), v_count, v_count);
                patch.m_poles = solve_spline_axis(patch.m_v_breaks, std::move(u_poles), 1, static_cast<int>(u_sites.size()));
                // Both sides of a strip use the same knot vector. Identify
                // boundary control variables by their Greville sites on the cube.
                for (std::size_t u_site_index = 0; u_site_index < u_sites.size(); ++u_site_index)
                    for (std::size_t v_site_index = 0; v_site_index < v_sites.size(); ++v_site_index)
                    {
                        if (u_site_index && v_site_index && u_site_index + 1 < u_sites.size() &&
                            v_site_index + 1 < v_sites.size())
                            continue;
                        auto &pole = patch.m_poles[u_site_index * v_sites.size() + v_site_index];
                        pole = seam_poles.try_emplace(cube(u_sites[u_site_index], v_sites[v_site_index]), pole)
                                   .first->second;
                    }
                const auto probes = [](const auto &p_axis)
                {
                    std::vector<double> result;
                    for (std::size_t interval_index = 1; interval_index < p_axis.size(); ++interval_index)
                        for (int sample_index = 0; sample_index < 4; ++sample_index)
                            result.push_back(
                                std::lerp(p_axis[interval_index - 1], p_axis[interval_index], sample_index * .25));
                    result.push_back(1);
                    return result;
                };
                std::vector<Point2> check;
                const auto u_probes = probes(patch.m_u_breaks), v_probes = probes(patch.m_v_breaks);
                for (double u_parameter : u_probes)
                    for (double v_parameter : v_probes)
                        check.push_back({u_parameter, v_parameter});
                for (const auto &tile_node : tile.m_nodes)
                    check.push_back(
                        {std::clamp((tile_node[0] - tile.m_bounds[0]) / (tile.m_bounds[1] - tile.m_bounds[0]), 0.,
                                    1.),
                         std::clamp((tile_node[1] - tile.m_bounds[2]) / (tile.m_bounds[3] - tile.m_bounds[2]), 0.,
                                    1.)});
                input.clear();
                for (const auto &[u_parameter, v_parameter] : check)
                    input.push_back(from_cube(cube(u_parameter, v_parameter), p_chart));
                const auto targets = m_mapper.evaluate_reference(p_state, input).m_positions;
                for (std::size_t probe_index = 0; probe_index < check.size(); ++probe_index)
                {
                    const auto [u_parameter, v_parameter] = check[probe_index];
                    const auto [patch_position, u_derivative, v_derivative] =
                        evaluate_patch(patch, u_parameter, v_parameter);
                    const auto &target_position = targets[probe_index];
                    const double error = std::hypot(patch_position[0] - target_position[0],
                                                    patch_position[1] - target_position[1],
                                                    patch_position[2] - target_position[2]);
                    if (!std::isfinite(error))
                        throw NumericalError("Nonfinite patch fit");
                    squared_sum += error * error;
                    if (error > fit.m_max_error && error > p_options.m_tolerance)
                    {
                        const auto u_strip = strip(tile, 0), v_strip = strip(tile, 1);
                        const double u_span_width =
                            (tile.m_bounds[1] - tile.m_bounds[0]) / (patch.m_u_breaks.size() - 1);
                        const double v_span_width =
                            (tile.m_bounds[3] - tile.m_bounds[2]) / (patch.m_v_breaks.size() - 1);
                        unresolved = u_span_width >= v_span_width ? u_strip : v_strip;
                        if (refinement_depth[*unresolved] >= 6)
                            unresolved = (*unresolved == u_strip ? v_strip : u_strip);
                    }
                    fit.m_max_error = std::max(fit.m_max_error, error);
                    ++samples;
                    double angle = 0;
                    if (u_parameter == 0 || v_parameter == 0 || u_parameter == 1 || v_parameter == 1)
                    {
                        Point3 normal{};
                        for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis)
                            normal[coordinate_axis] = u_derivative[(coordinate_axis + 1) % 3] *
                                                          v_derivative[(coordinate_axis + 2) % 3] -
                                                      u_derivative[(coordinate_axis + 2) % 3] *
                                                          v_derivative[(coordinate_axis + 1) % 3];
                        const double length = std::hypot(normal[0], normal[1], normal[2]);
                        if (length > 0)
                        {
                            for (auto &normal_component : normal)
                                normal_component /= length;
                            const auto [seam_entry, new_site] =
                                seam_normals.try_emplace(cube(u_parameter, v_parameter), normal);
                            if (!new_site)
                                angle = std::acos(std::clamp(std::inner_product(normal.begin(), normal.end(),
                                                                                seam_entry->second.begin(), 0.),
                                                             -1., 1.)) *
                                        180 / std::numbers::pi;
                            fit.m_max_seam_angle_deg = std::max(fit.m_max_seam_angle_deg, angle);
                        }
                    }
                    if (error > p_options.m_tolerance || (normal_passes < 2 && angle > .24))
                        for (int parameter_axis = 0; parameter_axis < 2; ++parameter_axis)
                        {
                            const auto key = strip(tile, parameter_axis);
                            const auto &strip_breaks = breaks.at(key);
                            const auto upper_break =
                                std::clamp(std::upper_bound(strip_breaks.begin(), strip_breaks.end(),
                                                            check[probe_index][parameter_axis]),
                                           strip_breaks.begin() + 1, strip_breaks.end() - 1);
                            auto &hints = error > p_options.m_tolerance ? proposed : normal_refinements;
                            hints[key].insert(std::midpoint(*(upper_break - 1), *upper_break));
                        }
                }
                fit.m_patches.push_back(std::move(patch));
            }
            fit.m_rms_error = std::sqrt(squared_sum / samples);
            if (fit.m_max_error <= p_options.m_tolerance)
            {
                proposed = std::move(normal_refinements);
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
                const auto cut = std::midpoint(lower_bound, upper_bound);
                if (!(cut > lower_bound && cut < upper_bound))
                    throw NumericalError("Spline tile reached coordinate precision");
                p_tiles = split_strip(std::move(p_tiles), axis, cut);
                for (int half = 0; half < 2; ++half)
                {
                    const Strip child{axis, half ? cut : lower_bound, half ? upper_bound : cut};
                    auto &strip_breaks = breaks[child];
                    strip_breaks = {0};
                    for (double break_coordinate : breaks.at(*unresolved))
                    {
                        const double local = 2 * break_coordinate - half;
                        if (local > 0 && local < 1)
                            strip_breaks.push_back(local);
                    }
                    strip_breaks.push_back(1);
                    refinement_depth[child] = refinement_depth[*unresolved] + 1;
                }
            }
        }
    }

    SplineFit SurfaceReconstructor::fit_spline_patches(const SurfaceState &p_state,
                                                       const FitOptions &p_options) const
    {
        if (!(p_options.m_tolerance > 0) || !std::isfinite(p_options.m_tolerance) || p_options.m_max_spans < 1 ||
            p_options.m_max_spans > 128 || !p_options.m_target_nodes)
            throw std::invalid_argument("Invalid patch fit options");
        const auto chart = select_axial_chart(p_state.m_geometry);
        auto tiles = partition_spline_tiles(p_state, chart, p_options);
        return fit_spline_tiles(p_state, std::move(tiles), chart, p_options);
    }
} // namespace cpgeo::detail
