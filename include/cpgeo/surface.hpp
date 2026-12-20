#pragma once

#include "evaluation.hpp"
#include "symmetry.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace cpgeo::api
{
    using SurfaceSnapshot = detail::Handle<const cpgeo_snapshot, cpgeo_snapshot_destroy>;

    namespace detail
    {
        /// Encodes the complete native path for a null-terminated C argument.
        /// @param[in] p_path Filesystem path in the platform's native encoding.
        /// @return UTF-8 bytes of the file path.
        [[nodiscard]] inline std::string utf8_path(const std::filesystem::path &p_path)
        {
            const auto path = p_path.u8string();
            if (path.find(u8'\0') != std::u8string::npos)
            {
                throw Error(CPGEO_INVALID_ARGUMENT, "Embedded null in file path");
            }
            return {path.begin(), path.end()};
        }
    }

    /// Move-only owner of bicubic patches and their measured fit errors.
    class SplineFit final
    {
        detail::Handle<const cpgeo_spline_fit, cpgeo_spline_fit_destroy> m_fit;

    public:
        using pointer = const cpgeo_spline_fit *;

        /// Creates an empty fit, including initialization and assignment from nullptr.
        SplineFit(std::nullptr_t = nullptr) noexcept {}

        /// Adopts a library-owned result.
        /// @param[in] p_fit Result of cpgeo_surface_fit_spline_patches, or null.
        explicit SplineFit(pointer p_fit) noexcept : m_fit(p_fit) {}

        /// Borrows the native fit until reset or ownership transfer.
        [[nodiscard]] pointer get() const noexcept { return this->m_fit.get(); }

        /// Provides read access to the fitted patch data.
        [[nodiscard]] pointer operator->() const noexcept { return this->get(); }

        /// Provides a reference to the owned fit.
        [[nodiscard]] const cpgeo_spline_fit &operator*() const noexcept { return *this->m_fit; }

        /// Reports whether this object owns a fit.
        [[nodiscard]] explicit operator bool() const noexcept { return this->get() != nullptr; }

        /// Tests for an empty fit.
        [[nodiscard]] bool operator==(std::nullptr_t) const noexcept { return this->get() == nullptr; }

        /// Releases the current fit and adopts an optional replacement.
        /// @param[in] p_fit Library-owned fit or null.
        void reset(pointer p_fit = nullptr) noexcept { this->m_fit.reset(p_fit); }

        /// Transfers destruction responsibility to the caller.
        [[nodiscard]] pointer release() noexcept { return this->m_fit.release(); }

        /// Writes the fitted bicubic patches as a STEP solid.
        /// @param[in] p_path Destination path in the native filesystem encoding.
        /// @throws Error Reports CPGEO_BACKEND_UNAVAILABLE for builds without Gmsh.
        void write_step(const std::filesystem::path &p_path) const
        {
            const auto path = detail::utf8_path(p_path);
            detail::call(__func__, cpgeo_spline_fit_write_step, this->get(), path.c_str());
        }
    };

    /// Physical spacing and relaxation limits for sampling.
    struct SamplingOptions : cpgeo_sampling_options
    {
        /// Configure a sampling pass.
        /// @param[in] p_seed_size Target edge length in model units.
        /// @param[in] p_smoothing_sweeps Number of relaxation sweeps.
        constexpr SamplingOptions(double p_seed_size = 1., std::size_t p_smoothing_sweeps = 10)
            : cpgeo_sampling_options{p_seed_size, p_smoothing_sweeps}
        {
        }
    };

    /// Sampling and control matching for reconstruction.
    struct ReconstructionOptions : cpgeo_reconstruction_options
    {
        /// Configure the reconstructed control mesh.
        /// @param[in] p_sampling Target spacing and relaxation sweeps.
        /// @param[in] p_fit_controls Enable control matching.
        /// @param[in] p_matching_alpha Matching regularization.
        constexpr ReconstructionOptions(SamplingOptions p_sampling = {}, bool p_fit_controls = true,
                                        double p_matching_alpha = 0.1)
            : cpgeo_reconstruction_options{p_sampling, p_fit_controls, p_matching_alpha}
        {
        }
    };

    /// Tolerance and size limits for bicubic patches.
    struct FitOptions : cpgeo_fit_options
    {
        /// Configure patch fitting.
        /// @param[in] p_tolerance Maximum sampled error in model units.
        /// @param[in] p_max_spans Maximum span count per axis.
        /// @param[in] p_target_nodes Target sample count per patch.
        constexpr FitOptions(double p_tolerance = 0.01, std::size_t p_max_spans = 64, std::size_t p_target_nodes = 64)
            : cpgeo_fit_options{p_tolerance, p_max_spans, p_target_nodes}
        {
        }
    };

    /// Surface construction parameters, independent of the lifetime of the surface.
    struct SurfaceOptions
    {
        std::size_t m_influence_count = 20;
        SymmetryGroup m_constraints{};
    };

    /// Move-only owner of a closed genus-zero control surface.
    class CPGEO final
    {
        using Surface = detail::Handle<cpgeo_surface, cpgeo_surface_destroy>;
        Surface m_surface;

        /// Adopts the independent native handle returned by model restoration.
        /// @param[in] p_surface Unique ownership of a loaded or deserialized surface.
        explicit CPGEO(Surface p_surface) noexcept : m_surface(std::move(p_surface)) {}

    public:
        /// Construct from control coordinates and optional reference knots.
        /// @param[in] p_control_mesh Oriented closed mesh.
        /// @param[in] p_options Influence count and symmetry constraints.
        /// @param[in] p_reference_nodes Optional unit-sphere coordinates [N,3] in control order.
        /// @param[in] p_restored_map Optional correspondence for an already stitched mesh.
        explicit CPGEO(MeshView p_control_mesh, const SurfaceOptions &p_options = {},
                       std::span<const double> p_reference_nodes = {}, SymmetryMapView p_restored_map = {})
        {
            const auto mesh = p_control_mesh.native();
            const auto group = p_options.m_constraints.native();
            const auto map = p_restored_map.native();
            const cpgeo_surface_options options{p_options.m_influence_count, &group, &map};
            if (p_reference_nodes.empty())
            {
                this->m_surface = detail::acquire<Surface>(__func__, cpgeo_surface_create, &mesh, &options);
            }
            else
            {
                if (p_reference_nodes.size() != p_control_mesh.m_vertices.size())
                {
                    throw Error(CPGEO_INVALID_ARGUMENT, "Mismatched reference node count");
                }
                this->m_surface = detail::acquire<Surface>(__func__, cpgeo_surface_create_with_reference, &mesh,
                                                           &options, p_reference_nodes.data());
            }
        }

        /// Restore the exact reference knots, fixed labels and symmetry map.
        /// @param[in] p_snapshot Independent state returned by snapshot().
        explicit CPGEO(const SurfaceSnapshot &p_snapshot)
        {
            if (!p_snapshot)
            {
                throw Error(CPGEO_INVALID_ARGUMENT, "Empty surface snapshot");
            }
            this->m_surface =
                detail::acquire<Surface>(__func__, cpgeo_surface_create_with_reference, &p_snapshot->m_control_mesh,
                                         &p_snapshot->m_options, p_snapshot->m_reference_nodes);
        }

        /// Borrow the native surface until destruction or ownership transfer.
        /// @return Native handle, or null after a move.
        [[nodiscard]] cpgeo_surface *get() const noexcept { return this->m_surface.get(); }

        /// Saves the current model with the .cpgeo suffix.
        /// @param[in] p_path Destination path in the native filesystem encoding.
        void save(const std::filesystem::path &p_path) const
        {
            const auto path = detail::utf8_path(p_path);
            detail::call(__func__, cpgeo_surface_save, this->get(), path.c_str());
        }

        /// Loads a binary .cpgeo model.
        /// @param[in] p_path Source path in the native filesystem encoding.
        /// @return Independent surface restored from the file.
        [[nodiscard]] static CPGEO load(const std::filesystem::path &p_path)
        {
            const auto path = detail::utf8_path(p_path);
            return CPGEO(detail::acquire<Surface>(__func__, cpgeo_surface_load, path.c_str()));
        }

        /// Serializes a consistent state in the file format used by save().
        /// @return Independent model bytes.
        [[nodiscard]] std::vector<std::uint8_t> save() const
        {
            using Buffer = detail::Handle<const cpgeo_buffer, cpgeo_buffer_destroy>;
            const auto buffer = detail::acquire<Buffer>(__func__, cpgeo_surface_serialize, this->get());
            const auto *bytes = static_cast<const std::uint8_t *>(buffer->m_data);
            return {bytes, bytes + buffer->m_size};
        }

        /// Restores a model from memory.
        /// @param[in] p_data Complete model bytes, borrowed for this call.
        /// @return Independent surface restored from the buffer.
        [[nodiscard]] static CPGEO load(std::span<const std::uint8_t> p_data)
        {
            return CPGEO(detail::acquire<Surface>(__func__, cpgeo_surface_deserialize, p_data.data(), p_data.size()));
        }

        /// Capture all control mesh and symmetry data.
        /// @return Independent result valid after mutation or destruction.
        [[nodiscard]] SurfaceSnapshot snapshot() const
        {
            return detail::acquire<SurfaceSnapshot>(__func__, cpgeo_snapshot_create, this->get());
        }

        /// Export the interactive surface viewer.
        /// @return Standalone UTF-8 HTML document.
        [[nodiscard]] std::string export_html() const
        {
            using Html = detail::Handle<const cpgeo_html, cpgeo_html_destroy>;
            const auto document = detail::acquire<Html>(__func__, cpgeo_surface_export_html, this->get());
            return {static_cast<const char *>(document->m_data), document->m_size};
        }

        /// Fetch the current fixed labels.
        /// @return Indices in current control order.
        [[nodiscard]] std::vector<Index> fixed_control_indices() const
        {
            std::size_t count{};
            detail::call(__func__, cpgeo_surface_fixed_control_indices, this->get(), nullptr, std::size_t{}, &count);
            std::vector<Index> fixed(count);
            if (count)
            {
                detail::call(__func__, cpgeo_surface_fixed_control_indices, this->get(), fixed.data(), fixed.size(),
                             &count);
                fixed.resize(count);
            }
            return fixed;
        }

        /// Replace physical controls without changing the reference knots.
        /// @param[in] p_points Flat coordinates [N,3] in current control order.
        /// @param[in] p_force Allow updating fixed coordinates.
        void set_control_points(std::span<const double> p_points, bool p_force = false)
        {
            detail::call(__func__, cpgeo_surface_set_control_points, this->get(), p_points.data(),
                         detail::rows(p_points.size(), 3), p_force);
        }

        /// Evaluate at unit-sphere reference points.
        /// @param[in] p_points Flat XYZ coordinates [N,3].
        /// @param[in] p_order Highest UV derivative order.
        /// @return Owned physical positions and requested derivatives.
        [[nodiscard]] EvaluationResult evaluate_reference(std::span<const double> p_points,
                                                          EvaluationOrder p_order = EvaluationOrder::position) const
        {
            return detail::evaluate(__func__, detail::rows(p_points.size(), 3), p_order,
                                    cpgeo_surface_evaluate_reference, this->get(), p_points.data());
        }

        /// Evaluate in the fixed stereographic chart.
        /// @param[in] p_points Flat UV pairs [N,2].
        /// @param[in] p_order Highest UV derivative order.
        /// @return Owned physical positions and requested derivatives.
        [[nodiscard]] EvaluationResult evaluate_uv(std::span<const double> p_points,
                                                   EvaluationOrder p_order = EvaluationOrder::position) const
        {
            return detail::evaluate(__func__, detail::rows(p_points.size(), 2), p_order, cpgeo_surface_evaluate_uv,
                                    this->get(), p_points.data());
        }

        /// Compute sparse weights at unit-sphere reference points.
        /// @param[in] p_points Flat XYZ coordinates [N,3].
        /// @param[in] p_order Highest UV derivative order.
        /// @return Independent CSR rows sharing control indices across all orders.
        [[nodiscard]] BasisValue basis_reference(std::span<const double> p_points,
                                                 EvaluationOrder p_order = EvaluationOrder::position) const
        {
            return detail::acquire<BasisValue>(__func__, cpgeo_surface_basis_reference, this->get(), p_points.data(),
                                               detail::rows(p_points.size(), 3),
                                               static_cast<cpgeo_basis_order>(p_order));
        }

        /// Compute sparse weights in the fixed stereographic chart.
        /// @param[in] p_points Flat UV pairs [N,2].
        /// @param[in] p_order Highest UV derivative order.
        /// @return Independent CSR rows sharing control indices across all orders.
        [[nodiscard]] BasisValue basis_uv(std::span<const double> p_points,
                                          EvaluationOrder p_order = EvaluationOrder::position) const
        {
            return detail::acquire<BasisValue>(__func__, cpgeo_surface_basis_uv, this->get(), p_points.data(),
                                               detail::rows(p_points.size(), 2),
                                               static_cast<cpgeo_basis_order>(p_order));
        }

        /// Sample the surface on the reference sphere.
        /// @param[in] p_options Target physical spacing and smoothing sweeps.
        /// @param[in] p_initial_nodes Optional reference seeds [N,3].
        /// @param[in] p_fixed_count Number of leading seeds to preserve.
        /// @return Owned reference triangulation.
        [[nodiscard]] TriangleMesh sample_reference_mesh(SamplingOptions p_options = {},
                                                         std::span<const double> p_initial_nodes = {},
                                                         std::size_t p_fixed_count = 0) const
        {
            return detail::acquire<TriangleMesh>(__func__, cpgeo_surface_sample_reference_mesh, this->get(), &p_options,
                                                 p_initial_nodes.data(), detail::rows(p_initial_nodes.size(), 3),
                                                 p_fixed_count);
        }

        /// Sample the physical surface in reference mesh order.
        /// @param[in] p_options Target physical spacing and smoothing sweeps.
        /// @param[in] p_initial_nodes Optional reference seeds [N,3].
        /// @param[in] p_fixed_count Number of leading seeds to preserve.
        /// @return Owned physical triangulation.
        [[nodiscard]] TriangleMesh sample_mesh(SamplingOptions p_options = {},
                                               std::span<const double> p_initial_nodes = {},
                                               std::size_t p_fixed_count = 0) const
        {
            return detail::acquire<TriangleMesh>(__func__, cpgeo_surface_sample_mesh, this->get(), &p_options,
                                                 p_initial_nodes.data(), detail::rows(p_initial_nodes.size(), 3),
                                                 p_fixed_count);
        }

        /// Reconstruct using the surface's current fixed labels and symmetry group.
        /// @param[in] p_options Sampling and control fitting settings.
        void reconstruct(ReconstructionOptions p_options = {})
        {
            detail::call(__func__, cpgeo_surface_reconstruct, this->get(), &p_options);
        }

        /// Compute the stitched mesh without mutating this surface.
        /// @param[in] p_group Symmetries and seam construction settings.
        /// @return Owned mesh with its orbit correspondences.
        [[nodiscard]] SymmetricMesh symmetry_preview(const SymmetryGroup &p_group) const
        {
            const auto group = p_group.native();
            return detail::acquire<SymmetricMesh>(__func__, cpgeo_surface_symmetry_preview, this->get(), &group);
        }

        /// Commit a stitched mesh and its symmetry map.
        /// @param[in] p_group Symmetries and seam construction settings.
        void symmetry_apply(const SymmetryGroup &p_group)
        {
            const auto group = p_group.native();
            detail::call(__func__, cpgeo_surface_symmetry_apply, this->get(), &group);
        }

        /// Fit bicubic patches to this surface.
        /// @param[in] p_options Position tolerance, span limit and target patch node count.
        /// @return Independent patches, chart and fit error measurements.
        [[nodiscard]] SplineFit fit_spline_patches(FitOptions p_options = {}) const
        {
            return detail::acquire<SplineFit>(__func__, cpgeo_surface_fit_spline_patches, this->get(), &p_options);
        }

        /// Fit this surface and export a STEP solid in millimetres.
        /// @param[in] p_path Destination path in the native filesystem encoding.
        /// @param[in] p_options Position tolerance, span limit and target patch node count.
        void export_step(const std::filesystem::path &p_path, FitOptions p_options = {}) const
        {
            const auto path = detail::utf8_path(p_path);
            detail::call(__func__, cpgeo_surface_export_step, this->get(), path.c_str(), &p_options);
        }
    };
}
