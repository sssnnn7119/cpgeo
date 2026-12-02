#include "utils/surface_functions.h"
#include "check.h"
#include <cmath>
#include <stdexcept>

/// Checks chart round trips, analytic derivatives at the south pole, and north-pole rejection.
///
/// @return Zero when all acceptance checks pass.
int main()
{
    using namespace cpgeo;
    const std::array<Point2, 2> uv_points{{{0, 0}, {2, 0}}};
    const std::array<Point3, 2> expected{{{0, 0, -1}, {1, 0, 0}}};
    const auto result = uv_to_reference(uv_points, EvaluationOrder::second);
    CHECK(result.m_positions.size() == 2 && result.m_first.size() == 2 && result.m_second.size() == 2);
    const auto back = reference_to_uv(result.m_positions);
    CHECK(back.size() == 2);
    for (std::size_t query_index = 0; query_index < uv_points.size(); ++query_index) {
        for (int axis = 0; axis < 3; ++axis)
            CHECK(std::abs(result.m_positions[query_index][axis] - expected[query_index][axis]) < 1e-12);
        for (int axis = 0; axis < 2; ++axis)
            CHECK(std::abs(back[query_index][axis] - uv_points[query_index][axis]) < 1e-12);
    }
    // At the south pole x_u = y_v = 1 and z_uu = z_vv = 1.
    for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis)
        for (int first_parameter_axis = 0; first_parameter_axis < 2; ++first_parameter_axis) {
            CHECK(std::abs(result.m_first[0][coordinate_axis][first_parameter_axis] -
                           (coordinate_axis == first_parameter_axis)) < 1e-12);
            for (int second_parameter_axis = 0; second_parameter_axis < 2; ++second_parameter_axis)
                CHECK(std::abs(result.m_second[0][coordinate_axis][first_parameter_axis][second_parameter_axis] -
                               (coordinate_axis == 2 && first_parameter_axis == second_parameter_axis)) <
                      1e-12);
        }
    const auto value = uv_to_reference(uv_points);
    CHECK(value.m_positions == result.m_positions && value.m_first.empty() && value.m_second.empty());
    const auto first = uv_to_reference(uv_points, EvaluationOrder::first);
    CHECK(first.m_positions == result.m_positions && first.m_first == result.m_first && first.m_second.empty());
    const auto empty = uv_to_reference({}, EvaluationOrder::second);
    CHECK(empty.m_positions.empty() && empty.m_first.empty() && empty.m_second.empty());
    CHECK(reference_to_uv({}).empty());
    const std::array<Point3, 1> north{{{0, 0, 1}}};
    try { (void)reference_to_uv(north); }
    catch (const std::invalid_argument &) { return 0; }
    CHECK(false);
}
