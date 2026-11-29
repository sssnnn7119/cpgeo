#include "surface.h"
#include "check.h"
#include <cmath>
#include <stdexcept>

/// Checks chart round trips, analytic derivatives at the south pole, and north-pole rejection.
///
/// @return Zero when all acceptance checks pass.
int main()
{
    using namespace cpgeo;
    const std::array<Point2, 2> uv{{{0, 0}, {2, 0}}};
    const std::array<Point3, 2> expected{{{0, 0, -1}, {1, 0, 0}}};
    const auto result = uv_to_reference(uv, EvaluationOrder::second);
    CHECK(result.positions.size() == 2 && result.first.size() == 2 && result.second.size() == 2);
    const auto back = reference_to_uv(result.positions);
    CHECK(back.size() == 2);
    for (std::size_t i = 0; i < uv.size(); ++i) {
        for (int axis = 0; axis < 3; ++axis)
            CHECK(std::abs(result.positions[i][axis] - expected[i][axis]) < 1e-12);
        for (int axis = 0; axis < 2; ++axis)
            CHECK(std::abs(back[i][axis] - uv[i][axis]) < 1e-12);
    }
    // At the south pole x_u = y_v = 1 and z_uu = z_vv = 1.
    for (int xyz = 0; xyz < 3; ++xyz)
        for (int a = 0; a < 2; ++a) {
            CHECK(std::abs(result.first[0][xyz][a] - (xyz == a)) < 1e-12);
            for (int b = 0; b < 2; ++b)
                CHECK(std::abs(result.second[0][xyz][a][b] - (xyz == 2 && a == b)) < 1e-12);
        }
    const auto value = uv_to_reference(uv);
    CHECK(value.positions == result.positions && value.first.empty() && value.second.empty());
    const auto first = uv_to_reference(uv, EvaluationOrder::first);
    CHECK(first.positions == result.positions && first.first == result.first && first.second.empty());
    const auto empty = uv_to_reference({}, EvaluationOrder::second);
    CHECK(empty.positions.empty() && empty.first.empty() && empty.second.empty());
    CHECK(reference_to_uv({}).empty());
    const std::array<Point3, 1> north{{{0, 0, 1}}};
    try { (void)reference_to_uv(north); }
    catch (const std::invalid_argument &) { return 0; }
    CHECK(false);
}
