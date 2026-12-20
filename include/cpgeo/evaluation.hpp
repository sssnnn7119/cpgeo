#pragma once

#include "detail/handle.hpp"

#include <span>
#include <vector>

namespace cpgeo::api
{
    using BasisValue = detail::Handle<const cpgeo_basis_value, cpgeo_basis_value_destroy>;

    /// Highest requested UV derivative order, including all lower orders.
    enum class EvaluationOrder : std::uint32_t
    {
        position = CPGEO_BASIS_VALUE,
        first = CPGEO_BASIS_FIRST,
        second = CPGEO_BASIS_SECOND
    };

    /// Owned row-major arrays filled directly by the C API.
    struct EvaluationResult
    {
        std::vector<double> m_positions; ///< Point coordinates [N,3].
        std::vector<double> m_first;     ///< UV first derivatives [N,3,2] or empty.
        std::vector<double> m_second;    ///< UV Hessians [N,3,2,2] or empty.
    };

    namespace detail
    {
        /// Allocate the requested derivative buffers and fill them in one call.
        /// @param[in] p_operation Name used in error reports.
        /// @param[in] p_count Query count.
        /// @param[in] p_order Highest derivative to request.
        /// @param[in] p_function Evaluation or chart conversion function.
        /// @param[in] p_args Inputs preceding the count and output descriptor.
        /// @return Evaluated positions and any requested derivatives.
        template <class Function, class... Args>
        [[nodiscard]] inline EvaluationResult evaluate(const char *p_operation, std::size_t p_count,
                                                       EvaluationOrder p_order, Function p_function, Args... p_args)
        {
            EvaluationResult result;
            if (p_order > EvaluationOrder::second || p_count > result.m_positions.max_size() / 12)
            {
                throw Error(CPGEO_INVALID_ARGUMENT, p_operation);
            }
            result.m_positions.resize(3 * p_count);
            cpgeo_evaluation_result output{result.m_positions.data(), nullptr, nullptr};
            if (p_order >= EvaluationOrder::first)
            {
                result.m_first.resize(6 * p_count);
                output.m_first = result.m_first.data();
            }
            if (p_order == EvaluationOrder::second)
            {
                result.m_second.resize(12 * p_count);
                output.m_second = result.m_second.data();
            }
            call(p_operation, p_function, p_args..., p_count, output);
            return result;
        }
    }

    /// Project unit directions into the fixed stereographic UV chart.
    /// @param[in] p_points Reference coordinates [N,3] away from the north pole.
    /// @return UV coordinates [N,2] in query order.
    [[nodiscard]] inline std::vector<double> reference_to_uv(std::span<const double> p_points)
    {
        const auto count = detail::rows(p_points.size(), 3);
        std::vector<double> uv(2 * count);
        detail::call(__func__, cpgeo_reference_to_uv, p_points.data(), count, uv.data());
        return uv;
    }

    /// Lift UV pairs to the unit reference sphere.
    /// @param[in] p_points UV coordinates [N,2].
    /// @param[in] p_order Highest requested derivative.
    /// @return Unit vectors and their requested UV derivatives.
    [[nodiscard]] inline EvaluationResult uv_to_reference(std::span<const double> p_points,
                                                          EvaluationOrder p_order = EvaluationOrder::position)
    {
        return detail::evaluate(__func__, detail::rows(p_points.size(), 2), p_order, cpgeo_uv_to_reference,
                                p_points.data());
    }
}
