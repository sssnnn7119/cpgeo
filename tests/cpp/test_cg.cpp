#include "runtime.h"
#include "utils/conjugate_gradient.h"
#include "check.h"
#include <array>
#include <cmath>

/// Checks the solution and stop reasons for convergence, iteration exhaustion, and curvature
/// breakdown.
///
/// @return Zero when all acceptance checks pass.
int main()
{
    cpgeo::set_max_threads(1);
    using namespace cpgeo;
    using utils::conjugate_gradient;
    constexpr std::array<std::size_t, 3> rows{0, 2, 4};
    constexpr std::array<cpgeo::Index, 4> columns{0, 1, 0, 1};
    constexpr std::array<double, 4> values{4, 1, 1, 3};
    constexpr std::array<double, 2> rhs{1, 2};
    const CsrMatrixView matrix{rows, columns, values};
    const auto result = conjugate_gradient(matrix, rhs, {});
    CHECK(result.stop == CgStop::converged && result.solution.size() == 2);
    CHECK(std::abs(result.solution[0] - 1.0 / 11) < 1e-10);
    CHECK(std::abs(result.solution[1] - 7.0 / 11) < 1e-10);

    const auto limited = conjugate_gradient(matrix, rhs, {.max_iterations = 1});
    CHECK(limited.stop == CgStop::iteration_limit && limited.solution.size() == 2);
    CHECK(std::abs(limited.solution[0] - 0.25) < 1e-10);
    CHECK(std::abs(limited.solution[1] - 0.5) < 1e-10);
    constexpr std::array<double, 4> zeros{};
    const auto breakdown = conjugate_gradient({rows, columns, zeros}, rhs, {});
    CHECK(breakdown.stop == CgStop::breakdown);
    CHECK(breakdown.solution == std::vector<double>({0, 0}));
}
