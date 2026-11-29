#include "utils/surface_functions.h"
#include "utils/sphere_frame.h"
#include "utils/chart_derivatives.h"
#include "utils/parallel_rows.h"
#include <stdexcept>

namespace cpgeo
{
    std::vector<Point2> reference_to_uv(const std::span<const Point3> p_points)
    {
        return utils::map_rows(p_points.size(), [&](const auto p_query_index) {
            return utils::project_to_chart(p_points[p_query_index], {});
        });
    }

    EvaluationResult uv_to_reference(const std::span<const Point2> p_uv_points, const EvaluationOrder p_order)
    {
        if (p_order < EvaluationOrder::position || p_order > EvaluationOrder::second)
            throw std::invalid_argument("Invalid derivative order");
        EvaluationResult result;
        if (p_order >= EvaluationOrder::first)
            result.m_first.resize(p_uv_points.size());
        if (p_order == EvaluationOrder::second)
            result.m_second.resize(p_uv_points.size());
        result.m_positions = utils::map_rows(p_uv_points.size(), [&](const auto p_query_index) {
            const auto point = utils::lift_from_chart(p_uv_points[p_query_index], {});
            if (p_order >= EvaluationOrder::first)
                result.m_first[p_query_index] = utils::chart_first(point, {});
            if (p_order == EvaluationOrder::second)
                result.m_second[p_query_index] = utils::chart_second(point, {}, result.m_first[p_query_index]);
            return point;
        });
        return result;
    }
} // namespace cpgeo
