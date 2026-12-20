#include "detail/surface_mapper.h"
#include "types/numerical_error.h"
#include "utils/chart_derivatives.h"
#include "utils/parallel_rows.h"
#include "utils/surface_functions.h"
#include <cmath>
#include <numeric>

namespace cpgeo::detail
{
    /// Compact radial weight shared by position and derivative queries.
    static double radial_weight(const double p_relative_radius)
    {
        const double remaining = 1 - p_relative_radius, squared = remaining * remaining;
        return squared * squared *
               (1 + p_relative_radius * (4 + p_relative_radius * (10 + 20 * p_relative_radius)));
    }

    BasisValue SurfaceMapper::compute_basis_row(const SurfaceState &p_state, const Point3 &p_point,
                                                const SphereFrame &p_frame,
                                                const EvaluationOrder p_order)
    {
        utils::validate_query(p_point, p_order);
        const bool first = p_order >= EvaluationOrder::first, second = p_order == EvaluationOrder::second;
        if (first && p_point == p_frame.m_pole)
            throw std::invalid_argument("Chart derivative at the projection pole");
        auto controls = p_state.m_support_index.candidates(p_point);
        const auto support_count = controls.size();
        BasisValue row{{0, support_count}, std::move(controls), std::vector<double>(support_count), {}, {}};
        if (support_count == 0)
            return row;
        const auto jacobian = first ? utils::chart_first(p_point, p_frame) : FirstDerivative{};
        const auto hessian = second ? utils::chart_second(p_point, p_frame, jacobian) : SecondDerivative{};
        if (first)
            row.m_first.resize(2 * support_count);
        if (second)
            row.m_second.resize(4 * support_count);
        double total = 0;
        Point2 total_first{};
        std::array<double, 4> total_second{};
        for (std::size_t support_index = 0; support_index < support_count; ++support_index) {
            const auto index = row.m_control_indices[support_index];
            const auto &knot = p_state.m_geometry.m_reference_nodes[index];
            const double radius = p_state.m_geometry.m_thresholds[index];
            const Point3 delta{p_point[0] - knot[0], p_point[1] - knot[1], p_point[2] - knot[2]};
            const double relative_radius = std::hypot(delta[0], delta[1], delta[2]) / radius;
            row.m_value[support_index] = radial_weight(relative_radius);
            total += row.m_value[support_index];
            if (!first)
                continue;
            // For radial w, gradient = g*delta and Hessian = g*I + h*delta*delta^T.
            // The factored expressions also hold at the center without dividing by t.
            const double remaining_radius = 1 - relative_radius,
                         remaining_radius_squared = remaining_radius * remaining_radius;
            const double inverse_radius_squared = 1 / (radius * radius);
            const double radial_gradient_factor = -140 * relative_radius * relative_radius *
                                                  remaining_radius_squared * remaining_radius *
                                                  inverse_radius_squared;
            Point2 slope{};
            for (int first_parameter_axis = 0; first_parameter_axis < 2; ++first_parameter_axis) {
                for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis)
                    slope[first_parameter_axis] +=
                        delta[coordinate_axis] * jacobian[coordinate_axis][first_parameter_axis];
                row.m_first[2 * support_index + first_parameter_axis] =
                    radial_gradient_factor * slope[first_parameter_axis];
                total_first[first_parameter_axis] += row.m_first[2 * support_index + first_parameter_axis];
            }
            if (!second)
                continue;
            const double radial_hessian_factor = 140 * remaining_radius_squared * (5 * relative_radius - 2) *
                                                 inverse_radius_squared * inverse_radius_squared;
            for (int first_parameter_axis = 0; first_parameter_axis < 2; ++first_parameter_axis)
                for (int second_parameter_axis = 0; second_parameter_axis < 2; ++second_parameter_axis) {
                    double curvature = 0;
                    for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis)
                        curvature += jacobian[coordinate_axis][first_parameter_axis] *
                                         jacobian[coordinate_axis][second_parameter_axis] +
                                     delta[coordinate_axis] *
                                         hessian[coordinate_axis][first_parameter_axis][second_parameter_axis];
                    const auto derivative_index = 2 * first_parameter_axis + second_parameter_axis;
                    row.m_second[4 * support_index + derivative_index] =
                        radial_gradient_factor * curvature +
                        radial_hessian_factor * slope[first_parameter_axis] * slope[second_parameter_axis];
                    total_second[derivative_index] += row.m_second[4 * support_index + derivative_index];
                }
        }
        if (!(total > 0))
            throw NumericalError("Zero total basis weight");
        for (std::size_t support_index = 0; support_index < support_count; ++support_index) {
            const double value = row.m_value[support_index] /= total;
            if (!first)
                continue;
            for (int first_parameter_axis = 0; first_parameter_axis < 2; ++first_parameter_axis)
                row.m_first[2 * support_index + first_parameter_axis] =
                    (row.m_first[2 * support_index + first_parameter_axis] -
                     value * total_first[first_parameter_axis]) /
                    total;
            if (!second)
                continue;
            for (int first_parameter_axis = 0; first_parameter_axis < 2; ++first_parameter_axis)
                for (int second_parameter_axis = 0; second_parameter_axis < 2; ++second_parameter_axis) {
                    const auto derivative_index = 2 * first_parameter_axis + second_parameter_axis;
                    row.m_second[4 * support_index + derivative_index] =
                        (row.m_second[4 * support_index + derivative_index] -
                         value * total_second[derivative_index] -
                         row.m_first[2 * support_index + first_parameter_axis] *
                             total_first[second_parameter_axis] -
                         row.m_first[2 * support_index + second_parameter_axis] *
                             total_first[first_parameter_axis]) /
                        total;
                }
        }
        return row;
    }

    BasisValue SurfaceMapper::basis_reference(const SurfaceState &p_state, const std::span<const Point3> p_points,
                                            const EvaluationOrder p_order) const
    {
        if (p_order < EvaluationOrder::position || p_order > EvaluationOrder::second)
            throw std::invalid_argument("Invalid derivative order");
        const auto rows = utils::map_rows(p_points.size(), [&](const auto p_query_index) {
            return compute_basis_row(p_state, p_points[p_query_index], {}, p_order);
        });
        BasisValue basis;
        basis.m_query_point_offsets.reserve(p_points.size() + 1);
        // Size the four parallel CSR fields once before concatenating the rows.
        constexpr std::array<std::size_t, 3> field_widths{1, 2, 4};
        const auto max_entries = basis.m_value.max_size() / field_widths[static_cast<std::size_t>(p_order)];
        for (const auto &row : rows) {
            const auto offset = basis.m_query_point_offsets.back();
            if (row.nonzero_count() > max_entries - offset)
                throw std::length_error("Basis batch exceeds the addressable size");
            basis.m_query_point_offsets.push_back(offset + row.nonzero_count());
        }
        const auto entries = basis.m_query_point_offsets.back();
        basis.m_control_indices.reserve(entries);
        basis.m_value.reserve(entries);
        if (p_order >= EvaluationOrder::first) basis.m_first.reserve(2 * entries);
        if (p_order == EvaluationOrder::second) basis.m_second.reserve(4 * entries);
        for (const auto &row : rows) {
            basis.m_control_indices.insert(basis.m_control_indices.end(), row.m_control_indices.begin(),
                                         row.m_control_indices.end());
            basis.m_value.insert(basis.m_value.end(), row.m_value.begin(), row.m_value.end());
            basis.m_first.insert(basis.m_first.end(), row.m_first.begin(), row.m_first.end());
            basis.m_second.insert(basis.m_second.end(), row.m_second.begin(), row.m_second.end());
        }
        return basis;
    }

    Point3 SurfaceMapper::evaluate_position(const SurfaceState &p_state, const Point3 &p_point)
    {
        PositionWorkspace workspace;
        return evaluate_position(p_state, p_point, workspace);
    }

    Point3 SurfaceMapper::evaluate_position(const SurfaceState &p_state, const Point3 &p_point,
                                             PositionWorkspace &p_workspace)
    {
        utils::validate_query(p_point, EvaluationOrder::position);
        auto &[indices, weights] = p_workspace;
        p_state.m_support_index.candidates(p_point, indices);
        weights.resize(indices.size());
        if (indices.empty())
            return {};
        const auto &geometry = p_state.m_geometry;
        double total = 0;
        for (std::size_t entry = 0; entry < indices.size(); ++entry) {
            const auto index = indices[entry];
            const auto &knot = geometry.m_reference_nodes[index];
            const double distance = std::hypot(p_point[0] - knot[0], p_point[1] - knot[1], p_point[2] - knot[2]);
            weights[entry] = radial_weight(distance / geometry.m_thresholds[index]);
            total += weights[entry];
        }
        if (!(total > 0))
            throw NumericalError("Zero total basis weight");

        // Normalize each weight before accumulation, matching the CSR evaluation order.
        Point3 position{};
        for (std::size_t entry = 0; entry < indices.size(); ++entry) {
            const auto &control = geometry.m_control_mesh.m_vertices[indices[entry]];
            const double weight = weights[entry] / total;
            for (std::size_t axis = 0; axis < position.size(); ++axis)
                position[axis] += control[axis] * weight;
        }
        return position;
    }

    EvaluationResult SurfaceMapper::evaluate_in_chart(const SurfaceState &p_state,
                                                      const std::span<const Point3> p_points,
                                                      const SphereFrame &p_frame, const EvaluationOrder p_order) const
    {
        if (p_order < EvaluationOrder::position || p_order > EvaluationOrder::second)
            throw std::invalid_argument("Invalid derivative order");
        EvaluationResult result;
        if (p_order >= EvaluationOrder::first)
            result.m_first.resize(p_points.size());
        if (p_order == EvaluationOrder::second)
            result.m_second.resize(p_points.size());
        // Keep the position sum in the same loop for every order so rounding is consistent.
        result.m_positions = utils::map_rows(p_points.size(), [&](const auto p_query_index) {
            const auto row = compute_basis_row(p_state, p_points[p_query_index], p_frame, p_order);
            Point3 position{};
            for (std::size_t support_index = 0; support_index < row.m_value.size(); ++support_index) {
                const auto &control = p_state.m_geometry.m_control_mesh.m_vertices[row.m_control_indices[support_index]];
                for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis) {
                    position[coordinate_axis] += control[coordinate_axis] * row.m_value[support_index];
                    if (p_order >= EvaluationOrder::first)
                        for (int first_parameter_axis = 0; first_parameter_axis < 2; ++first_parameter_axis)
                            result.m_first[p_query_index][coordinate_axis][first_parameter_axis] +=
                                control[coordinate_axis] * row.m_first[2 * support_index + first_parameter_axis];
                    if (p_order == EvaluationOrder::second)
                        for (int first_parameter_axis = 0; first_parameter_axis < 2; ++first_parameter_axis)
                            for (int second_parameter_axis = 0; second_parameter_axis < 2;
                                 ++second_parameter_axis)
                                result.m_second[p_query_index][coordinate_axis][first_parameter_axis]
                                             [second_parameter_axis] +=
                                    control[coordinate_axis] *
                                    row.m_second[4 * support_index + 2 * first_parameter_axis +
                                               second_parameter_axis];
                }
            }
            return position;
        });
        return result;
    }

    EvaluationResult SurfaceMapper::evaluate_reference(const SurfaceState &p_state,
                                                       const std::span<const Point3> p_points,
                                                       const EvaluationOrder p_order) const
    {
        return evaluate_in_chart(p_state, p_points, {}, p_order);
    }

    EvaluationResult SurfaceMapper::evaluate_uv(const SurfaceState &p_state,
                                                const std::span<const Point2> p_uv_points,
                                                const EvaluationOrder p_order) const
    {
        return evaluate_reference(p_state, uv_to_reference(p_uv_points).m_positions, p_order);
    }

    BasisValue SurfaceMapper::basis_uv(const SurfaceState &p_state, const std::span<const Point2> p_uv_points,
                                       const EvaluationOrder p_order) const
    {
        return basis_reference(p_state, uv_to_reference(p_uv_points).m_positions, p_order);
    }
} // namespace cpgeo::detail
