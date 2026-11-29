#include "detail/surface_mapper.h"
#include "types/numerical_error.h"
#include "utils/chart_derivatives.h"
#include "utils/parallel_rows.h"
#include "utils/surface_functions.h"
#include <cmath>
#include <numeric>

namespace cpgeo::detail
{
    BasisValue SurfaceMapper::compute_basis_row(const SurfaceSnapshot &geometry, const Point3 &point,
                                                std::vector<Index> controls, const SphereFrame &frame,
                                                const EvaluationOrder order)
    {
        utils::validate_query(point, order);
        const bool first = order >= EvaluationOrder::first, second = order == EvaluationOrder::second;
        if (first && point == frame.pole)
            throw std::invalid_argument("Chart derivative at the projection pole");
        const auto n = controls.size();
        BasisValue row{{0, n}, std::move(controls), std::vector<double>(n), {}, {}};
        if (n == 0)
            return row;
        const auto jacobian = first ? utils::chart_first(point, frame) : FirstDerivative{};
        const auto hessian = second ? utils::chart_second(point, frame, jacobian) : SecondDerivative{};
        if (first)
            row.first.resize(2 * n);
        if (second)
            row.second.resize(4 * n);
        double total = 0;
        Point2 total_first{};
        std::array<double, 4> total_second{};
        for (std::size_t i = 0; i < n; ++i) {
            const auto index = row.control_indices[i];
            const auto &knot = geometry.reference_nodes[index];
            const double radius = geometry.thresholds[index];
            const Point3 delta{point[0] - knot[0], point[1] - knot[1], point[2] - knot[2]};
            const double t = std::hypot(delta[0], delta[1], delta[2]) / radius;
            const double s = 1 - t, s2 = s * s;
            row.value[i] = s2 * s2 * (1 + t * (4 + t * (10 + 20 * t)));
            total += row.value[i];
            if (!first)
                continue;
            // For radial w, gradient = g*delta and Hessian = g*I + h*delta*delta^T.
            // The factored expressions also hold at the center without dividing by t.
            const double inv_r2 = 1 / (radius * radius);
            const double g = -140 * t * t * s2 * s * inv_r2;
            Point2 slope{};
            for (int a = 0; a < 2; ++a) {
                for (int k = 0; k < 3; ++k)
                    slope[a] += delta[k] * jacobian[k][a];
                row.first[2 * i + a] = g * slope[a];
                total_first[a] += row.first[2 * i + a];
            }
            if (!second)
                continue;
            const double h = 140 * s2 * (5 * t - 2) * inv_r2 * inv_r2;
            for (int a = 0; a < 2; ++a)
                for (int b = 0; b < 2; ++b) {
                    double curvature = 0;
                    for (int k = 0; k < 3; ++k)
                        curvature += jacobian[k][a] * jacobian[k][b] + delta[k] * hessian[k][a][b];
                    const auto ab = 2 * a + b;
                    row.second[4 * i + ab] = g * curvature + h * slope[a] * slope[b];
                    total_second[ab] += row.second[4 * i + ab];
                }
        }
        if (!(total > 0))
            throw NumericalError("Zero total basis weight");
        for (std::size_t i = 0; i < n; ++i) {
            const double value = row.value[i] /= total;
            if (!first)
                continue;
            for (int a = 0; a < 2; ++a)
                row.first[2 * i + a] = (row.first[2 * i + a] - value * total_first[a]) / total;
            if (!second)
                continue;
            for (int a = 0; a < 2; ++a)
                for (int b = 0; b < 2; ++b) {
                    const auto ab = 2 * a + b;
                    row.second[4 * i + ab] =
                        (row.second[4 * i + ab] - value * total_second[ab] - row.first[2 * i + a] * total_first[b] -
                         row.first[2 * i + b] * total_first[a]) /
                        total;
                }
        }
        return row;
    }

    BasisValue SurfaceMapper::assemble_basis(const SurfaceState &state, const std::span<const Point3> points,
                                             const SphereFrame &frame, const EvaluationOrder order) const
    {
        if (order < EvaluationOrder::position || order > EvaluationOrder::second)
            throw std::invalid_argument("Invalid derivative order");
        const auto rows = utils::map_rows(points.size(), [&](const auto i) {
            return compute_basis_row(state.geometry, points[i], state.support_index.candidates(points[i]), frame,
                                     order);
        });
        BasisValue basis;
        basis.query_point_offsets.reserve(points.size() + 1);
        // Size the four parallel CSR fields once before concatenating the rows.
        constexpr std::array<std::size_t, 3> field_widths{1, 2, 4};
        const auto max_entries = basis.value.max_size() / field_widths[static_cast<std::size_t>(order)];
        for (const auto &row : rows) {
            const auto offset = basis.query_point_offsets.back();
            if (row.nonzero_count() > max_entries - offset)
                throw std::length_error("Basis batch exceeds the addressable size");
            basis.query_point_offsets.push_back(offset + row.nonzero_count());
        }
        const auto entries = basis.query_point_offsets.back();
        basis.control_indices.reserve(entries);
        basis.value.reserve(entries);
        if (order >= EvaluationOrder::first) basis.first.reserve(2 * entries);
        if (order == EvaluationOrder::second) basis.second.reserve(4 * entries);
        for (const auto &row : rows) {
            basis.control_indices.insert(basis.control_indices.end(), row.control_indices.begin(),
                                         row.control_indices.end());
            basis.value.insert(basis.value.end(), row.value.begin(), row.value.end());
            basis.first.insert(basis.first.end(), row.first.begin(), row.first.end());
            basis.second.insert(basis.second.end(), row.second.begin(), row.second.end());
        }
        return basis;
    }

    EvaluationResult SurfaceMapper::evaluate_in_chart(const SurfaceState &state,
                                                      const std::span<const Point3> points,
                                                      const SphereFrame &frame, const EvaluationOrder order) const
    {
        if (order < EvaluationOrder::position || order > EvaluationOrder::second)
            throw std::invalid_argument("Invalid derivative order");
        EvaluationResult result;
        if (order >= EvaluationOrder::first)
            result.first.resize(points.size());
        if (order == EvaluationOrder::second)
            result.second.resize(points.size());
        result.positions = utils::map_rows(points.size(), [&](const auto i) {
            const auto row = compute_basis_row(state.geometry, points[i], state.support_index.candidates(points[i]),
                                               frame, order);
            Point3 position{};
            for (std::size_t j = 0; j < row.value.size(); ++j) {
                const auto &control = state.geometry.control_mesh.vertices[row.control_indices[j]];
                for (int d = 0; d < 3; ++d) {
                    position[d] += control[d] * row.value[j];
                    if (order >= EvaluationOrder::first)
                        for (int a = 0; a < 2; ++a)
                            result.first[i][d][a] += control[d] * row.first[2 * j + a];
                    if (order == EvaluationOrder::second)
                        for (int a = 0; a < 2; ++a)
                            for (int b = 0; b < 2; ++b)
                                result.second[i][d][a][b] += control[d] * row.second[4 * j + 2 * a + b];
                }
            }
            return position;
        });
        return result;
    }

    EvaluationResult SurfaceMapper::evaluate_reference(const SurfaceState &state,
                                                       const std::span<const Point3> points,
                                                       const EvaluationOrder order) const
    {
        return evaluate_in_chart(state, points, {}, order);
    }

    EvaluationResult SurfaceMapper::evaluate_uv(const SurfaceState &state, const std::span<const Point2> uv,
                                                const EvaluationOrder order) const
    {
        return evaluate_reference(state, uv_to_reference(uv).positions, order);
    }

    BasisValue SurfaceMapper::basis_reference(const SurfaceState &state, const std::span<const Point3> points,
                                              const EvaluationOrder order) const
    {
        return assemble_basis(state, points, {}, order);
    }

    BasisValue SurfaceMapper::basis_uv(const SurfaceState &state, const std::span<const Point2> uv,
                                       const EvaluationOrder order) const
    {
        return basis_reference(state, uv_to_reference(uv).positions, order);
    }
} // namespace cpgeo::detail
