#pragma once

#include "types/basis_value.h"
#include "types/coordinates.h"
#include "types/evaluation_order.h"
#include "types/evaluation_result.h"
#include "types/fit_options.h"
#include "types/mesh_view.h"
#include "types/numerical_error.h"
#include "types/reconstruction_options.h"
#include "types/sampling_options.h"
#include "types/spline_fit.h"
#include "types/surface_options.h"
#include "types/surface_snapshot.h"
#include "types/symmetric_mesh.h"
#include "types/symmetry_mirror_options.h"
#include "types/symmetry_rotational_options.h"
#include "types/triangle_mesh.h"
#include "utils/surface_functions.h"

#include <cstddef>
#include <memory>
#include <span>
#include <vector>

namespace cpgeo
{
    // Owns a fully initialized, closed genus-zero surface. Inputs are borrowed
    // only for the call. Readers may overlap; mutations serialize with all other
    // operations on this instance and publish only on success.
    class Surface final
    {
    public:
        /// Builds a surface from a closed genus-zero control mesh. The surface owns its
        /// geometry after construction.
        ///
        /// @param[in] p_control_mesh Closed genus-zero control mesh in physical space, with faces
        ///     indexing its vertices.
        /// @param[in] p_options Control influence count.
        explicit Surface(MeshView p_control_mesh, const SurfaceOptions &p_options = {});

        /// Releases the surface after its last concurrent operation has finished. Previously
        /// returned snapshots remain valid.
        ~Surface();
        /// Keeps each surface bound to its own geometry and synchronization state.
        ///
        /// @param[in] p_other Source surface for the deleted copy operation.
        Surface(const Surface &p_other) = delete;
        /// Prevents replacing a surface by copying another instance.
        ///
        /// @param[in] p_other Source surface for the deleted copy operation.
        Surface &operator=(const Surface &p_other) = delete;

        /// Captures the surface at one point in time.
        ///
        /// @return An independent copy of the geometry, options, and symmetry correspondence.
        [[nodiscard]] SurfaceSnapshot snapshot() const;

        /// Replaces the physical positions in control-point order. Requires the current point
        /// count and preserves the reference domain.
        ///
        /// @param[in] p_control_points New physical positions in the existing control-point order
        ///     and count.
        void set_control_points(std::span<const Point3> p_control_points);

        /// Rebuilds the reference domain for a replacement closed control mesh and clears the
        /// previous symmetry groups.
        ///
        /// @param[in] p_control_mesh Closed genus-zero control mesh in physical space, with faces
        ///     indexing its vertices.
        void replace_control_mesh(MeshView p_control_mesh);

        /// Evaluates physical positions and their fixed-chart UV derivatives through order.
        ///
        /// @param[in] p_reference_points Unit-sphere coordinates [N,3].
        /// @param[in] p_order Highest requested order. The default returns positions only.
        /// @return Positions [N,3], first derivatives [N,3,2] from order one, and second
        ///     derivatives [N,3,2,2] at order two. Higher-order vectors are empty.
        /// @throws std::invalid_argument A derivative query includes the fixed chart pole.
        [[nodiscard]] EvaluationResult evaluate_reference(
            std::span<const Point3> p_reference_points,
            EvaluationOrder p_order = EvaluationOrder::position) const;

        /// Evaluates physical positions and their fixed-chart UV derivatives through order.
        ///
        /// @param[in] p_uv_points Fixed-chart coordinates [N,2].
        /// @param[in] p_order Highest requested order. The default returns positions only.
        /// @return Positions [N,3], first derivatives [N,3,2] from order one, and second
        ///     derivatives [N,3,2,2] at order two. Higher-order vectors are empty.
        [[nodiscard]] EvaluationResult evaluate_uv(
            std::span<const Point2> p_uv_points,
            EvaluationOrder p_order = EvaluationOrder::position) const;

        /// Computes normalized control-point weights and their fixed-chart UV derivatives.
        ///
        /// @param[in] p_reference_points Unit-sphere coordinates [N,3] in query order.
        /// @param[in] p_order Highest derivative order, inclusive. The default returns weights only.
        /// @return One CSR row per query. All orders share the same control indices.
        ///     Higher-order arrays are empty.
        /// @throws std::invalid_argument A derivative query includes the fixed chart pole.
        [[nodiscard]] BasisValue basis_reference(
            std::span<const Point3> p_reference_points,
            EvaluationOrder p_order = EvaluationOrder::position) const;

        /// Computes normalized control-point weights and their fixed-chart UV derivatives.
        ///
        /// @param[in] p_uv_points Fixed-chart UV coordinates [N,2] in query order.
        /// @param[in] p_order Highest derivative order, inclusive. The default returns weights only.
        /// @return One CSR row per query. All orders share the same control indices.
        ///     Higher-order arrays are empty.
        [[nodiscard]] BasisValue basis_uv(
            std::span<const Point2> p_uv_points,
            EvaluationOrder p_order = EvaluationOrder::position) const;

        /// Samples the surface on its reference sphere.
        ///
        /// @param[in] p_options Target physical edge length and number of smoothing sweeps.
        /// @param[in] p_initial_nodes Ordered unit-sphere seeds. An empty span selects the
        ///     current reference nodes.
        /// @param[in] p_fixed_count Number of leading seeds whose reference coordinates and
        ///     indices are fixed.
        /// @return An owned unit-sphere triangulation with the fixed seed prefix preserved.
        [[nodiscard]] TriangleMesh sample_reference_mesh(const SamplingOptions &p_options = {},
                                                         std::span<const Point3> p_initial_nodes = {}, std::size_t p_fixed_count = 0) const;

        /// Maps the reference sampling mesh into physical space.
        ///
        /// @param[in] p_options Target physical edge length and number of smoothing sweeps.
        /// @param[in] p_initial_nodes Ordered unit-sphere seeds. An empty span selects the
        ///     current reference nodes.
        /// @param[in] p_fixed_count Number of leading seeds whose reference coordinates and
        ///     indices are fixed.
        /// @return Physical vertices with the ordering and connectivity of
        ///     sample_reference_mesh for the same inputs.
        [[nodiscard]] TriangleMesh sample_mesh(const SamplingOptions &p_options = {},
                                               std::span<const Point3> p_initial_nodes = {}, std::size_t p_fixed_count = 0) const;

        /// Approximates the surface with bicubic patches within the sampled position tolerance.
        ///
        /// @param[in] p_options Position tolerance in model units, span limit, and target node
        ///     count per patch.
        /// @return Patches, chart information, and sampled position and seam errors.
        [[nodiscard]] SplineFit fit_spline_patches(const FitOptions &p_options = {}) const;

        /// Rebuilds the control mesh and clears previous symmetry groups.
        ///
        /// @param[in] p_options Sampling settings, control-fitting switch, and regularization
        ///     weight.
        /// @param[in] p_fixed_control_indices Current indices of controls to retain at their
        ///     exact physical positions.
        /// @return New indices of the fixed controls in input order.
        [[nodiscard]] std::vector<Index> reconstruct(const ReconstructionOptions &p_options = {},
                                                     std::span<const Index> p_fixed_control_indices = {});

        /// Previews reflection about the selected plane.
        ///
        /// @param[in] p_options Mirror plane, offset in physical coordinates, and side to retain.
        /// @return An independent physical mesh and the corresponding control-point pairs.
        [[nodiscard]] SymmetricMesh symmetry_mirror_preview(const SymmetryMirrorOptions &p_options = {}) const;

        /// Replaces the control mesh, reference domain, and correspondence with the
        /// mirror-symmetric model in one update.
        ///
        /// @param[in] p_options Mirror plane, offset in physical coordinates, and side to retain.
        void symmetry_mirror_apply(const SymmetryMirrorOptions &p_options = {});

        /// Previews periodic replication about the physical Z axis.
        ///
        /// @param[in] p_options Number of periods about the physical Z axis.
        /// @return An independent physical mesh and control indices grouped by rotation period.
        [[nodiscard]] SymmetricMesh symmetry_rotational_preview(const SymmetryRotationalOptions &p_options = {}) const;

        /// Replaces the control mesh, reference domain, and correspondence with the
        /// rotationally symmetric model in one update.
        ///
        /// @param[in] p_options Number of periods about the physical Z axis.
        void symmetry_rotational_apply(const SymmetryRotationalOptions &p_options = {});

    private:
        class Impl;
        std::unique_ptr<Impl> m_impl;
    };
} // namespace cpgeo
