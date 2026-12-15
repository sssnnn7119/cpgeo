#include "utils/chart_derivatives.h"
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace cpgeo::utils
{
    void validate_query(const Point3 &p_point, const EvaluationOrder p_order)
    {
        const double norm = std::inner_product(p_point.begin(), p_point.end(), p_point.begin(), 0.);
        if (!(std::abs(norm - 1) <= 1e-9) || p_order < EvaluationOrder::position || p_order > EvaluationOrder::second)
            throw std::invalid_argument("Expected a unit reference point and order 0, 1 or 2");
    }

    FirstDerivative chart_first(const Point3 &p_point, const SphereFrame &p_frame)
    {
        const auto &[tangent_axis, bitangent_axis, pole] = p_frame;
        const Point2 local{std::inner_product(p_point.begin(), p_point.end(), tangent_axis.begin(), 0.),
                           std::inner_product(p_point.begin(), p_point.end(), bitangent_axis.begin(), 0.)};
        // |p-pole|^2 / 4 equals (1-p.pole)/2 and retains precision near the pole.
        double factor = 0;
        for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis)
            factor += 0.25 * (p_point[coordinate_axis] - pole[coordinate_axis]) *
                      (p_point[coordinate_axis] - pole[coordinate_axis]);
        FirstDerivative first{};
        for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis)
            for (int first_parameter_axis = 0; first_parameter_axis < 2; ++first_parameter_axis)
                first[coordinate_axis][first_parameter_axis] =
                    factor * (first_parameter_axis == 0 ? tangent_axis[coordinate_axis]
                                                        : bitangent_axis[coordinate_axis]) -
                    0.5 * local[first_parameter_axis] * (p_point[coordinate_axis] - pole[coordinate_axis]);
        return first;
    }

    SecondDerivative chart_second(const Point3 &p_point, const SphereFrame &p_frame, const FirstDerivative &p_first)
    {
        const auto &[tangent_axis, bitangent_axis, pole] = p_frame;
        SecondDerivative second{};
        for (int first_parameter_axis = 0; first_parameter_axis < 2; ++first_parameter_axis) {
            const auto &axis = first_parameter_axis == 0 ? tangent_axis : bitangent_axis;
            const double local = std::inner_product(p_point.begin(), p_point.end(), axis.begin(), 0.);
            for (int second_parameter_axis = 0; second_parameter_axis < 2; ++second_parameter_axis) {
                double factor_derivative = 0, local_derivative = 0;
                for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis) {
                    factor_derivative -=
                        0.5 * p_first[coordinate_axis][second_parameter_axis] * pole[coordinate_axis];
                    local_derivative += p_first[coordinate_axis][second_parameter_axis] * axis[coordinate_axis];
                }
                for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis)
                    second[coordinate_axis][first_parameter_axis][second_parameter_axis] =
                        factor_derivative * axis[coordinate_axis] -
                        0.5 * (local_derivative * (p_point[coordinate_axis] - pole[coordinate_axis]) +
                               local * p_first[coordinate_axis][second_parameter_axis]);
            }
        }
        return second;
    }
} // namespace cpgeo::utils
