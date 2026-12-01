#pragma once

#include "../types/surface_state.h"
#include "../types/basis_value.h"
#include "../types/coordinates.h"
#include "../types/evaluation_order.h"
#include "../types/evaluation_result.h"
#include "../types/sphere_frame.h"
#include "../types/surface_snapshot.h"

#include <span>
#include <vector>

namespace cpgeo::detail
{
    class SurfaceMapper
    {
    public:
        /// Evaluates physical positions and their fixed-chart UV derivatives through order.
        ///
        /// @param[in] p_state Geometry and support index from one surface state.
        /// @param[in] p_reference_points Unit-sphere coordinates [N,3].
        /// @param[in] p_order Highest requested order. The default returns positions only.
        /// @return Positions [N,3], first derivatives [N,3,2] from order one, and second
        ///     derivatives [N,3,2,2] at order two. Higher-order vectors are empty.
        /// @throws std::invalid_argument A derivative query includes the fixed chart pole.
        [[nodiscard]] EvaluationResult evaluate_reference(
            const SurfaceState &p_state, std::span<const Point3> p_reference_points,
            EvaluationOrder p_order = EvaluationOrder::position) const;

        /// Evaluates physical positions and their fixed-chart UV derivatives through order.
        ///
        /// @param[in] p_state Geometry and support index from one surface state.
        /// @param[in] p_uv_points Fixed-chart coordinates [N,2].
        /// @param[in] p_order Highest requested order. The default returns positions only.
        /// @return Positions [N,3], first derivatives [N,3,2] from order one, and second
        ///     derivatives [N,3,2,2] at order two. Higher-order vectors are empty.
        [[nodiscard]] EvaluationResult evaluate_uv(
            const SurfaceState &p_state, std::span<const Point2> p_uv_points,
            EvaluationOrder p_order = EvaluationOrder::position) const;

        /// Computes normalized control-point weights and their fixed-chart UV derivatives.
        ///
        /// @param[in] p_state Geometry and support index from one surface state.
        /// @param[in] p_reference_points Unit-sphere coordinates [N,3] in query order.
        /// @param[in] p_order Highest derivative order, inclusive. The default returns weights only.
        /// @return One CSR row per query. All orders share the same control indices.
        ///     Higher-order arrays are empty.
        /// @throws std::invalid_argument A derivative query includes the fixed chart pole.
        [[nodiscard]] BasisValue basis_reference(
            const SurfaceState &p_state, std::span<const Point3> p_reference_points,
            EvaluationOrder p_order = EvaluationOrder::position) const;

        /// Computes normalized control-point weights and their fixed-chart UV derivatives.
        ///
        /// @param[in] p_state Geometry and support index from one surface state.
        /// @param[in] p_uv_points Fixed-chart UV coordinates [N,2] in query order.
        /// @param[in] p_order Highest derivative order, inclusive. The default returns weights only.
        /// @return One CSR row per query. All orders share the same control indices.
        ///     Higher-order arrays are empty.
        [[nodiscard]] BasisValue basis_uv(
            const SurfaceState &p_state, std::span<const Point2> p_uv_points,
            EvaluationOrder p_order = EvaluationOrder::position) const;

        /// Evaluates the surface in a patch-local stereographic chart.
        ///
        /// @param[in] p_state Surface geometry and its matching reference-domain support index.
        /// @param[in] p_reference_points Unit-sphere coordinates, one (x,y,z) vector per query.
        /// @param[in] p_frame Orthonormal axes and projection pole defining the local
        ///     stereographic chart.
        /// @param[in] p_order Highest derivative order in the supplied chart, inclusive.
        /// @return Physical positions and requested derivatives with respect to the supplied
        ///     chart coordinates.
        [[nodiscard]] EvaluationResult evaluate_in_chart(const SurfaceState &p_state,
                                                         std::span<const Point3> p_reference_points, const SphereFrame &p_frame,
                                                         EvaluationOrder p_order = EvaluationOrder::position) const;

    private:
        /// Assembles the sparse basis for a batch of chart queries.
        ///
        /// @param[in] p_state Surface geometry and its matching reference-domain support index.
        /// @param[in] p_reference_points Unit-sphere coordinates, one (x,y,z) vector per query.
        /// @param[in] p_frame Orthonormal axes and projection pole defining the local
        ///     stereographic chart.
        /// @param[in] p_order Highest derivative order to include in the result.
        /// @return One CSR row per query with weights and all derivatives through order.
        [[nodiscard]] BasisValue assemble_basis(const SurfaceState &p_state, std::span<const Point3> p_reference_points,
                                                const SphereFrame &p_frame, EvaluationOrder p_order) const;

        /// Evaluates the normalized compact-support basis for a single query.
        ///
        /// @param[in] p_geometry Snapshot containing reference nodes and their support
        ///     thresholds.
        /// @param[in] p_reference_point One query direction on the unit reference sphere.
        /// @param[in] p_control_indices Owned indices of the control points contributing to this query,
        ///     in result order.
        /// @param[in] p_frame Orthonormal axes and projection pole defining the local
        ///     stereographic chart.
        /// @param[in] p_order Highest derivative order to include in the result.
        /// @return One CSR row containing weights and chart derivatives through order in the
        ///     supplied control-index order.
        [[nodiscard]] static BasisValue compute_basis_row(const SurfaceSnapshot &p_geometry,
                                                          const Point3 &p_reference_point, std::vector<Index> p_control_indices,
                                                          const SphereFrame &p_frame, EvaluationOrder p_order);
    };
} // namespace cpgeo::detail
