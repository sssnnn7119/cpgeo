#pragma once

#include "detail/surface_builder.h"
#include "detail/surface_mapper.h"
#include "detail/surface_reconstructor.h"
#include "detail/surface_symmetry.h"
#include "types/surface_state.h"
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
#include "types/symmetry_group.h"
#include "types/triangle_mesh.h"
#include "utils/surface_functions.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <shared_mutex>
#include <span>
#include <string>
#include <vector>

namespace cpgeo
{
    // Owns a fully initialized, closed genus-zero surface. Inputs are borrowed
    // only for the call. Readers may overlap; mutations serialize with all other
    // operations on this instance and publish only on success.
    class CPGEO final
    {
    public:
        /// Builds a surface from a closed genus-zero control mesh. The surface owns its
        /// geometry after construction.
        ///
        /// @param[in] p_control_mesh Closed genus-zero control mesh in physical space, with faces
        ///     indexing its vertices.
        /// @param[in] p_options Control influence count.
        explicit CPGEO(MeshView p_control_mesh, const SurfaceOptions &p_options = {});

        /// Takes ownership of an existing half-edge control mesh and builds its reference knots.
        /// @param[in] p_control_mesh Owned physical mesh with established connectivity.
        /// @param[in] p_options Surface construction options.
        explicit CPGEO(TriangleMesh p_control_mesh, const SurfaceOptions &p_options = {}, SymmetryMap p_restored = {},
                       std::vector<Point3> p_reference = {});

        /// Releases the surface after its last concurrent operation has finished. Previously
        /// returned snapshots remain valid.
        ~CPGEO() = default;
        /// Keeps each surface bound to its own geometry and synchronization state.
        ///
        /// @param[in] p_other Source surface for the deleted copy operation.
        CPGEO(const CPGEO &p_other) = delete;
        /// Prevents replacing a surface by copying another instance.
        ///
        /// @param[in] p_other Source surface for the deleted copy operation.
        CPGEO &operator=(const CPGEO &p_other) = delete;

        /// Captures the surface at one point in time.
        ///
        /// @return An independent copy of the geometry, options, and symmetry correspondence.
        [[nodiscard]] SurfaceSnapshot snapshot() const;

        /// Atomically saves a binary .cpgeo model at the requested path.
        void save(const std::filesystem::path &p_path) const;

        /// Restores a binary .cpgeo model.
        [[nodiscard]] static CPGEO load(const std::filesystem::path &p_path);

        /// Encodes one consistent surface snapshot for an in-memory stream.
        [[nodiscard]] std::vector<std::uint8_t> save() const;

        /// Rebuilds the surface and its support index from an in-memory model.
        [[nodiscard]] static CPGEO load(std::span<const std::uint8_t> p_data);

        /// Builds a standalone UTF-8 viewer from a single locked surface state.
        [[nodiscard]] std::string export_html() const;

        /// Replaces the physical positions in control-point order. Requires the current point
        /// count and preserves the reference domain.
        ///
        /// @param[in] p_control_points New physical positions in the existing control-point order
        ///     and count.
        void set_control_points(std::span<const Point3> p_control_points, bool p_force = false);
        [[nodiscard]] std::vector<Index> fixed_control_indices() const;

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

        /// Fit a consistent surface snapshot and write the resulting STEP solid in millimetres.
        /// @param[in] p_path Destination file.
        /// @param[in] p_options Position tolerance, span limit and target nodes per patch.
        void export_step(const std::filesystem::path &p_path, const FitOptions &p_options = {}) const;

        /// Rebuilds from the stored fixed controls and symmetry generators.
        void reconstruct(const ReconstructionOptions &p_options = {});

        /// Computes the stitched control mesh for a finite group of physical symmetries.
        /// @param[in] p_options Group generators, primary region and fixed controls.
        /// @return Mesh, fixed prefix and indexed affine transformations.
        [[nodiscard]] SymmetricMesh symmetry_preview(const SymmetryGroup &p_options) const;

        /// Publishes the stitched mesh, reference parameterization and correspondence together.
        /// @param[in] p_options Group generators, primary region and fixed controls.
        void symmetry_apply(const SymmetryGroup &p_options);

    private:
        // The reconstructor borrows the builder and mapper throughout its lifetime.
        mutable std::shared_mutex m_state_mutex;
        const detail::SurfaceBuilder m_builder{};
        const detail::SurfaceMapper m_mapper{};
        const detail::SurfaceReconstructor m_reconstructor;
        const detail::SurfaceSymmetry m_symmetry{};
        detail::SurfaceState m_state;
    };
} // namespace cpgeo
