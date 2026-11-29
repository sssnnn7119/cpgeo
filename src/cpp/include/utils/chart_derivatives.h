#pragma once

#include "../types/sphere_frame.h"
#include "../types/evaluation_order.h"

namespace cpgeo::utils
{
    /// Checks a reference query and its requested chart order.
    /// @param[in] point Unit-sphere position in reference coordinates.
    /// @param[in] order Highest requested derivative order.
    void validate_query(const Point3 &point, EvaluationOrder order);

    /// Computes the Jacobian of the inverse stereographic projection.
    /// @param[in] point Reference-sphere position.
    /// @param[in] frame Orthonormal chart axes.
    /// @return Cartesian derivatives with respect to the two chart coordinates.
    FirstDerivative chart_first(const Point3 &point, const SphereFrame &frame);

    /// Computes the Hessian of the inverse stereographic projection.
    /// @param[in] point Reference-sphere position.
    /// @param[in] frame Orthonormal chart axes.
    /// @param[in] first Chart Jacobian at the same point.
    /// @return Cartesian second derivatives in chart axes.
    SecondDerivative chart_second(const Point3 &point, const SphereFrame &frame, const FirstDerivative &first);
} // namespace cpgeo::utils
