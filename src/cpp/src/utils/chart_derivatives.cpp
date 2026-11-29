#include "utils/chart_derivatives.h"
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace cpgeo::utils
{
    void validate_query(const Point3 &point, const EvaluationOrder order)
    {
        const double norm = std::inner_product(point.begin(), point.end(), point.begin(), 0.);
        if (!(std::abs(norm - 1) <= 1e-9) || order < EvaluationOrder::position || order > EvaluationOrder::second)
            throw std::invalid_argument("Expected a unit reference point and order 0, 1 or 2");
    }

    FirstDerivative chart_first(const Point3 &point, const SphereFrame &frame)
    {
        const auto &[x, y, pole] = frame;
        const Point2 local{std::inner_product(point.begin(), point.end(), x.begin(), 0.),
                           std::inner_product(point.begin(), point.end(), y.begin(), 0.)};
        // |p-pole|^2 / 4 equals (1-p.pole)/2 and retains precision near the pole.
        double factor = 0;
        for (int k = 0; k < 3; ++k)
            factor += 0.25 * (point[k] - pole[k]) * (point[k] - pole[k]);
        FirstDerivative first{};
        for (int k = 0; k < 3; ++k)
            for (int a = 0; a < 2; ++a)
                first[k][a] = factor * (a == 0 ? x[k] : y[k]) - 0.5 * local[a] * (point[k] - pole[k]);
        return first;
    }

    SecondDerivative chart_second(const Point3 &point, const SphereFrame &frame, const FirstDerivative &first)
    {
        const auto &[x, y, pole] = frame;
        SecondDerivative second{};
        for (int a = 0; a < 2; ++a) {
            const auto &axis = a == 0 ? x : y;
            const double local = std::inner_product(point.begin(), point.end(), axis.begin(), 0.);
            for (int b = 0; b < 2; ++b) {
                double df = 0, dlocal = 0;
                for (int k = 0; k < 3; ++k) {
                    df -= 0.5 * first[k][b] * pole[k];
                    dlocal += first[k][b] * axis[k];
                }
                for (int k = 0; k < 3; ++k)
                    second[k][a][b] = df * axis[k] - 0.5 * (dlocal * (point[k] - pole[k]) + local * first[k][b]);
            }
        }
        return second;
    }
} // namespace cpgeo::utils
