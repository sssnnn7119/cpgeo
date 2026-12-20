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
        /// Reusable buffers owned by a single stream of position queries.
        struct PositionWorkspace
        {
            std::vector<Index> m_control_indices;
            std::vector<double> m_weights;
        };

        /// Evaluates one physical position for a query on the unit sphere.
        /// @param[in] p_state Geometry and its matching support index.
        /// @param[in] p_point Unit reference coordinate.
        /// @return Physical position in model coordinates.
        [[nodiscard]] static Point3 evaluate_position(const SurfaceState &p_state, const Point3 &p_point);

        /// Evaluates successive positions with one workspace per worker.
        /// @param[in] p_state Geometry and its matching support index.
        /// @param[in] p_point Unit reference coordinate.
        /// @param[in,out] p_workspace Storage for active controls and unnormalized weights.
        /// @return Physical position in model coordinates.
        [[nodiscard]] static Point3 evaluate_position(const SurfaceState &p_state, const Point3 &p_point,
                                                      PositionWorkspace &p_workspace);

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
        /// Evaluates the normalized compact-support basis for a single query.
        ///
        /// @param[in] p_state Reference nodes, thresholds and their support index.
        /// @param[in] p_reference_point One query direction on the unit reference sphere.
        /// @param[in] p_frame Orthonormal axes and projection pole defining the local
        ///     stereographic chart.
        /// @param[in] p_order Highest derivative order to include in the result.
        /// @return One CSR row of weights and chart derivatives in support-index order.
        [[nodiscard]] static BasisValue compute_basis_row(const SurfaceState &p_state,
                                                          const Point3 &p_reference_point,
                                                          const SphereFrame &p_frame, EvaluationOrder p_order);
    };
} // namespace cpgeo::detail
