#include "utils/surface_functions.h"
#include "utils/sphere_frame.h"
#include "utils/chart_derivatives.h"
#include "utils/parallel_rows.h"
#include <stdexcept>

namespace cpgeo
{
    std::vector<Point2> reference_to_uv(const std::span<const Point3> points)
    {
        return utils::map_rows(points.size(), [&](const auto i) { return utils::project_to_chart(points[i], {}); });
    }

    EvaluationResult uv_to_reference(const std::span<const Point2> uv, const EvaluationOrder order)
    {
        if (order < EvaluationOrder::position || order > EvaluationOrder::second)
            throw std::invalid_argument("Invalid derivative order");
        EvaluationResult result;
        if (order >= EvaluationOrder::first)
            result.first.resize(uv.size());
        if (order == EvaluationOrder::second)
            result.second.resize(uv.size());
        result.positions = utils::map_rows(uv.size(), [&](const auto i) {
            const auto point = utils::lift_from_chart(uv[i], {});
            if (order >= EvaluationOrder::first)
                result.first[i] = utils::chart_first(point, {});
            if (order == EvaluationOrder::second)
                result.second[i] = utils::chart_second(point, {}, result.first[i]);
            return point;
        });
        return result;
    }
} // namespace cpgeo
