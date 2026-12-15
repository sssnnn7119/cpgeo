#pragma once

#include "../types/sphere_frame.h"
#include "../types/evaluation_order.h"

namespace cpgeo::utils
{
    /// Checks a reference query and its requested chart order.
    /// @param[in] p_point Unit-sphere position in reference coordinates.
    /// @param[in] p_order Highest requested derivative order.
    void validate_query(const Point3 &p_point, EvaluationOrder p_order);

    /// Computes the Jacobian of the inverse stereographic projection.
    /// @param[in] p_point Reference-sphere position.
    /// @param[in] p_frame Orthonormal chart axes.
    /// @return Cartesian derivatives with respect to the two chart coordinates.
    FirstDerivative chart_first(const Point3 &p_point, const SphereFrame &p_frame);

    /// Computes the Hessian of the inverse stereographic projection.
    /// @param[in] p_point Reference-sphere position.
    /// @param[in] p_frame Orthonormal chart axes.
    /// @param[in] p_first Chart Jacobian at the same point.
    /// @return Cartesian second derivatives in chart axes.
    SecondDerivative chart_second(const Point3 &p_point, const SphereFrame &p_frame, const FirstDerivative &p_first);
} // namespace cpgeo::utils
