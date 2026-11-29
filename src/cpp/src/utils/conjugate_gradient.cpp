#include "utils/conjugate_gradient.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace cpgeo::utils
{
    CgResult conjugate_gradient(const CsrMatrixView matrix, const std::span<const double> rhs,
                                const CgOptions &options)
    {
        const auto &[rows, columns, values] = matrix;
        const auto n = rhs.size();
        if (rows.size() != n + 1 || rows.front() != 0 || rows.back() != values.size() ||
            columns.size() != values.size() || !std::is_sorted(rows.begin(), rows.end()) ||
            std::any_of(columns.begin(), columns.end(), [n](Index i) { return i < 0 || std::size_t(i) >= n; }) ||
            !(options.residual_tolerance >= 0) || !(options.curvature_floor >= 0))
            throw std::invalid_argument("Invalid CG matrix or options");
        std::vector<double> x(n), residual(rhs.begin(), rhs.end()), direction(residual), product(n);
        double squared = std::inner_product(residual.begin(), residual.end(), residual.begin(), 0.);
        for (std::size_t step = 0;; ++step) {
            if (!std::isfinite(squared))
                return {CgStop::breakdown, std::move(x)};
            if (std::sqrt(squared) <= options.residual_tolerance)
                return {CgStop::converged, std::move(x)};
            if (step == options.max_iterations)
                return {CgStop::iteration_limit, std::move(x)};
            double curvature = 0;
            for (std::size_t i = 0; i < n; ++i) {
                double sum = 0;
                for (auto j = rows[i]; j < rows[i + 1]; ++j)
                    sum += values[j] * direction[columns[j]];
                product[i] = sum;
                curvature += sum * direction[i];
            }
            if (!std::isfinite(curvature) || curvature == 0 || std::abs(curvature) < options.curvature_floor)
                return {CgStop::breakdown, std::move(x)};
            const double alpha = squared / curvature;
            double next_squared = 0;
            bool finite_solution = true;
            // Store the candidate in the spent matrix-product buffer. A breakdown
            // can still return the previous finite solution without a rollback.
            for (std::size_t i = 0; i < n; ++i) {
                residual[i] -= alpha * product[i];
                next_squared += residual[i] * residual[i];
                product[i] = x[i] + alpha * direction[i];
                finite_solution &= std::isfinite(product[i]);
            }
            if (!finite_solution || !std::isfinite(next_squared))
                return {CgStop::breakdown, std::move(x)};
            x.swap(product);
            const double beta = next_squared / squared;
            for (std::size_t i = 0; i < n; ++i)
                direction[i] = residual[i] + beta * direction[i];
            squared = next_squared;
        }
    }
} // namespace cpgeo::utils
