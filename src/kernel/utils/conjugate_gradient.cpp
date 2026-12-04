#include "utils/conjugate_gradient.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace cpgeo::utils
{
    CgResult conjugate_gradient(const CsrMatrixView p_matrix, const std::span<const double> p_right_hand_side,
                                const CgOptions &p_options)
    {
        const auto &[rows, columns, values] = p_matrix;
        const auto equation_count = p_right_hand_side.size();
        if (rows.size() != equation_count + 1 || rows.front() != 0 || rows.back() != values.size() ||
            columns.size() != values.size() || !std::is_sorted(rows.begin(), rows.end()) ||
            std::any_of(columns.begin(), columns.end(),
                        [equation_count](Index p_row_index) {
                            return p_row_index < 0 || std::size_t(p_row_index) >= equation_count;
                        }) ||
            !(p_options.m_residual_tolerance >= 0) || !(p_options.m_curvature_floor >= 0))
            throw std::invalid_argument("Invalid CG matrix or options");
        std::vector<double> solution_values(equation_count),
            residual(p_right_hand_side.begin(), p_right_hand_side.end()), direction(residual),
            product(equation_count);
        double squared = std::inner_product(residual.begin(), residual.end(), residual.begin(), 0.);
        for (std::size_t step = 0;; ++step) {
            if (!std::isfinite(squared))
                return {CgStop::breakdown, std::move(solution_values)};
            if (std::sqrt(squared) <= p_options.m_residual_tolerance)
                return {CgStop::converged, std::move(solution_values)};
            if (step == p_options.m_max_iterations)
                return {CgStop::iteration_limit, std::move(solution_values)};
            double curvature = 0;
            for (std::size_t row_index = 0; row_index < equation_count; ++row_index) {
                double sum = 0;
                for (auto entry_index = rows[row_index]; entry_index < rows[row_index + 1]; ++entry_index)
                    sum += values[entry_index] * direction[columns[entry_index]];
                product[row_index] = sum;
                curvature += sum * direction[row_index];
            }
            if (!std::isfinite(curvature) || curvature == 0 || std::abs(curvature) < p_options.m_curvature_floor)
                return {CgStop::breakdown, std::move(solution_values)};
            const double alpha = squared / curvature;
            double next_squared = 0;
            bool finite_solution = true;
            // Store the candidate in the spent matrix-product buffer. A breakdown
            // can still return the previous finite solution without a rollback.
            for (std::size_t row_index = 0; row_index < equation_count; ++row_index) {
                residual[row_index] -= alpha * product[row_index];
                next_squared += residual[row_index] * residual[row_index];
                product[row_index] = solution_values[row_index] + alpha * direction[row_index];
                finite_solution &= std::isfinite(product[row_index]);
            }
            if (!finite_solution || !std::isfinite(next_squared))
                return {CgStop::breakdown, std::move(solution_values)};
            solution_values.swap(product);
            const double beta = next_squared / squared;
            for (std::size_t row_index = 0; row_index < equation_count; ++row_index)
                direction[row_index] = residual[row_index] + beta * direction[row_index];
            squared = next_squared;
        }
    }
} // namespace cpgeo::utils
