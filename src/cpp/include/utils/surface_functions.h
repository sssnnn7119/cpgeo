#pragma once

#include "../types/coordinates.h"
#include "../types/evaluation_order.h"
#include "../types/evaluation_result.h"

#include <span>
#include <vector>

namespace cpgeo
{
    /// Projects unit vectors to the fixed chart using (2x,2y)/(1-z).
    ///
    /// @param[in] reference_points Unit-sphere coordinates, one (x,y,z) vector per query.
    ///     Excludes the north pole.
    /// @return One (u,v) pair per query, in input order.
    /// @throws std::invalid_argument A query is the north pole.
    [[nodiscard]] std::vector<Point2> reference_to_uv(std::span<const Point3> reference_points);

    /// Lifts chart coordinates to the unit sphere.
    ///
    /// @param[in] uv_points Fixed-chart coordinates, one (u,v) pair per query.
    /// @param[in] order Highest requested UV derivative order, including lower orders.
    /// @return Positions and requested derivatives in query order. Omitted derivative arrays
    ///     are empty.
    [[nodiscard]] EvaluationResult uv_to_reference(std::span<const Point2> uv_points,
                                                   EvaluationOrder order = EvaluationOrder::position);
} // namespace cpgeo
