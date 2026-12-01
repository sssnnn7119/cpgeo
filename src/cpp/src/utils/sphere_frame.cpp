#include "utils/sphere_frame.h"
#include "utils/chart_derivatives.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace cpgeo::utils
{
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
