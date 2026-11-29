#include "utils/sphere_frame.h"
#include "utils/chart_derivatives.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace cpgeo::utils
{
    /// Normalizes a nonzero chart axis.
    /// @param[in] p_direction Nonzero axis in reference space.
    /// @return Unit direction.
    static Point3 unit_vector(Point3 p_direction)
    {
        const double norm = std::hypot(p_direction[0], p_direction[1], p_direction[2]);
        for (auto &component : p_direction)
            component /= norm;
        return p_direction;
    }

    SphereFrame choose_patch_frame(const std::span<const Point3> p_vertices)
    {
        Point3 opposite_center{}, pole{};
        for (const auto &reference_point : p_vertices)
            for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis)
                opposite_center[coordinate_axis] -= reference_point[coordinate_axis];
        double best = -1;
        const auto consider = [&](const Point3 &p_axis) {
            if (std::hypot(p_axis[0], p_axis[1], p_axis[2]) < 1e-12)
                return;
            const auto candidate = unit_vector(p_axis);
            double margin = 2;
            for (const auto &reference_point : p_vertices)
                margin =
                    std::min(margin, 1. - std::inner_product(reference_point.begin(), reference_point.end(),
                                                             candidate.begin(), 0.));
            if (margin > best) {
                pole = candidate;
                best = margin;
            }
        };
        consider(opposite_center);
        for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis) {
            Point3 axis{};
            axis[coordinate_axis] = 1;
            consider(axis);
            axis[coordinate_axis] = -1;
            consider(axis);
        }
        consider({1, 1, 1});
        const auto least_aligned_component =
            std::min_element(pole.begin(), pole.end(), [](double p_first_component, double p_second_component) {
                return std::abs(p_first_component) < std::abs(p_second_component);
            });
        const auto coordinate_axis = std::size_t(least_aligned_component - pole.begin());
        Point3 transverse{};
        transverse[(coordinate_axis + 1) % 3] = -pole[(coordinate_axis + 2) % 3];
        transverse[(coordinate_axis + 2) % 3] = pole[(coordinate_axis + 1) % 3];
        const auto tangent = unit_vector(transverse);
        return {tangent,
                {pole[1] * tangent[2] - pole[2] * tangent[1], pole[2] * tangent[0] - pole[0] * tangent[2],
                 pole[0] * tangent[1] - pole[1] * tangent[0]},
                pole};
    }

    Point2 project_to_chart(const Point3 &p_point, const SphereFrame &p_frame)
    {
        validate_query(p_point, EvaluationOrder::position);
        const double distance =
            std::hypot(p_point[0] - p_frame.m_pole[0], p_point[1] - p_frame.m_pole[1], p_point[2] - p_frame.m_pole[2]);
        if (distance == 0)
            throw std::invalid_argument("Chart pole has no finite UV coordinates");
        return {4 * (std::inner_product(p_point.begin(), p_point.end(), p_frame.m_tangent.begin(), 0.) / distance) /
                    distance,
                4 * (std::inner_product(p_point.begin(), p_point.end(), p_frame.m_bitangent.begin(), 0.) / distance) /
                    distance};
    }

    Point3 lift_from_chart(const Point2 &p_chart_coordinates, const SphereFrame &p_frame)
    {
        if (!std::isfinite(p_chart_coordinates[0]) || !std::isfinite(p_chart_coordinates[1]))
            throw std::invalid_argument("Expected finite UV coordinates");
        const double scale = std::max({2., std::abs(p_chart_coordinates[0]), std::abs(p_chart_coordinates[1])});
        const double u_coordinate = p_chart_coordinates[0] / scale, v_coordinate = p_chart_coordinates[1] / scale,
                     projection_factor = 2 / scale;
        const double projection_denominator =
            u_coordinate * u_coordinate + v_coordinate * v_coordinate + projection_factor * projection_factor;
        const Point3 local{2 * projection_factor * u_coordinate / projection_denominator,
                           2 * projection_factor * v_coordinate / projection_denominator,
                           1 - 2 * projection_factor * projection_factor / projection_denominator};
        Point3 point{};
        for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis)
            point[coordinate_axis] = local[0] * p_frame.m_tangent[coordinate_axis] +
                                     local[1] * p_frame.m_bitangent[coordinate_axis] +
                                     local[2] * p_frame.m_pole[coordinate_axis];
        return point;
    }
} // namespace cpgeo::utils
