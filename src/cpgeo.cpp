#include <cpgeo.h>
#include "runtime.h"
#include "detail/spline_exporter.h"
#include "utils/surface_functions.h"
#include "utils/triangulation.h"
#include "utils/symmetry_generators.h"
#include "cpgeo/cpgeo.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

uint32_t cpgeo_abi_version(void)
{
    return CPGEO_ABI_VERSION;
}

cpgeo_status cpgeo_set_max_threads(const size_t p_max_threads)
{
    cpgeo::set_max_threads(p_max_threads);
    return CPGEO_OK;
}

cpgeo_status cpgeo_get_max_threads(size_t *const p_out_max_threads)
{
    if (!p_out_max_threads)
        return CPGEO_INVALID_ARGUMENT;
    *p_out_max_threads = cpgeo::get_max_threads();
    return CPGEO_OK;
}

struct cpgeo_surface
{
    cpgeo::CPGEO m_model;
};

namespace
{
    // Each C result is the public base of an owning allocation. Its pointers are
    // published only after the backing vectors reach their final addresses.
    cpgeo::SymmetryGroup symmetry_group_options(const cpgeo_symmetry_group &p_group);

    struct OwnedSnapshot : cpgeo_snapshot
    {
        std::unique_ptr<double[]> m_vertices, m_knots, m_transforms, m_generators;
        std::unique_ptr<int32_t[]> m_faces, m_groups;
        std::vector<double> m_radii;
        std::vector<int32_t> m_fixed;
        cpgeo_symmetry_group m_constraints = CPGEO_SYMMETRY_GROUP_INIT;
    };

    struct OwnedBasis : cpgeo_basis_value
    {
        cpgeo::BasisValue m_storage;
    };

    struct OwnedHtml : cpgeo_html
    {
        std::string m_document;
    };

    struct OwnedBuffer : cpgeo_buffer
    {
        std::vector<std::uint8_t> m_bytes;
    };

    /// Translates a complete adapter operation into a public status.
    /// @tparam SystemError Status for system failures specific to file operations.
    /// @param[in] p_operation Validates input, performs the call and commits its output.
    /// @return C status corresponding to the operation's result.
    template <cpgeo_status SystemError = CPGEO_INTERNAL_ERROR, class Function>
    cpgeo_status guarded(const Function &p_operation) noexcept
    {
        try
        {
            p_operation();
            return CPGEO_OK;
        }
        catch (const std::invalid_argument &)
        {
            return CPGEO_INVALID_ARGUMENT;
        }
        catch (const std::length_error &)
        {
            return CPGEO_INVALID_ARGUMENT;
        }
        catch (const cpgeo::NumericalError &)
        {
            return CPGEO_NUMERICAL_FAILURE;
        }
        catch (const cpgeo::detail::GmshUnavailable &)
        {
            return CPGEO_BACKEND_UNAVAILABLE;
        }
        catch (const std::bad_alloc &)
        {
            return CPGEO_OUT_OF_MEMORY;
        }
        catch (const std::system_error &)
        {
            return SystemError;
        }
        catch (...)
        {
            return CPGEO_INTERNAL_ERROR;
        }
    }

    /// Checks a required input or output address.
    /// @param[in] p_address Borrowed address from the C caller.
    template <class ElementType>
    void require(ElementType *const p_address)
    {
        if (!p_address)
            throw std::invalid_argument("Required pointer is NULL");
    }

    /// Converts a UTF-8 C path to the platform's filesystem encoding.
    /// @param[in] p_path Null-terminated path borrowed from the caller.
    /// @return Native file path.
    std::filesystem::path native_path(const char *p_path)
    {
        require(p_path);
        const std::string_view bytes(p_path);
        if (bytes.empty())
            throw std::invalid_argument("Empty file path");
        return std::filesystem::path(std::u8string(bytes.begin(), bytes.end()));
    }

    /// Copies a flat buffer into independent array objects for the kernel.
    /// @param[in] p_source Row-major input array, nullable for an empty batch.
    /// @param[in] p_count Number of complete rows.
    /// @return An owned vector in input order.
    template <std::size_t row_width, class ElementType>
    auto read_rows(const ElementType *const p_source, const std::size_t p_count)
    {
        std::vector<std::array<ElementType, row_width>> rows;
        if (p_count > rows.max_size())
            throw std::length_error("Array exceeds the addressable size");
        if (p_count)
            require(p_source);
        rows.resize(p_count);
        for (std::size_t row_index = 0; row_index < p_count; ++row_index)
            std::copy_n(p_source + row_index * row_width, row_width, rows[row_index].begin());
        return rows;
    }

    /// Copies control mesh buffers into kernel storage.
    /// @param[in] p_mesh Mesh descriptor borrowed for this call.
    /// @return An owned physical control mesh.
    cpgeo::TriangleMesh read_mesh(const cpgeo_mesh *const p_mesh)
    {
        require(p_mesh);
        constexpr auto max_index = std::size_t(std::numeric_limits<cpgeo::Index>::max());
        if (p_mesh->m_vertex_count > max_index || p_mesh->m_triangle_count > max_index / 3)
            throw std::length_error("Control mesh exceeds the half-edge index range");
        return {read_rows<3>(p_mesh->m_vertices, p_mesh->m_vertex_count),
                read_rows<3>(p_mesh->m_triangles, p_mesh->m_triangle_count)};
    }

    /// Flattens fixed-width rows into a contiguous C result buffer.
    /// @param[in] p_rows Source rows in kernel order.
    /// @return Owned scalars in row-major order.
    template <class RowRange>
    auto flatten(const RowRange &p_rows)
    {
        using Row = typename RowRange::value_type;
        using ElementType = typename Row::value_type;
        constexpr auto row_width = std::tuple_size_v<Row>;
        if (p_rows.empty())
            return std::unique_ptr<ElementType[]>{};
        if (p_rows.size() > std::vector<ElementType>{}.max_size() / row_width)
            throw std::length_error("Result exceeds the addressable size");
        auto values = std::make_unique_for_overwrite<ElementType[]>(p_rows.size() * row_width);
        auto destination = values.get();
        for (const auto &row : p_rows)
            destination = std::copy(row.begin(), row.end(), destination);
        return values;
    }

    /// Reads the full C enum representation, including invalid values supplied by C callers.
    /// @param[in] p_raw Requested basis order from the ABI.
    /// @return Corresponding cumulative kernel order.
    cpgeo::EvaluationOrder basis_order(const cpgeo_basis_order p_raw)
    {
        if (p_raw > CPGEO_BASIS_SECOND)
            throw std::invalid_argument("Invalid basis order");
        return static_cast<cpgeo::EvaluationOrder>(p_raw);
    }

    /// Deduces the cumulative evaluation order from caller-owned output buffers.
    /// @param[in] p_output Result buffer descriptor.
    /// @param[in] p_count Query count controlling required arrays.
    /// @return Highest requested derivative order.
    cpgeo::EvaluationOrder output_order(const cpgeo_evaluation_result p_output, const size_t p_count)
    {
        if (p_count && (!p_output.m_positions || (p_output.m_second && !p_output.m_first)))
            throw std::invalid_argument("Incomplete evaluation buffers");
        // Compare ranges as addresses, including when outputs belong to unrelated allocations.
        const std::array<double *, 3> buffers{p_output.m_positions, p_output.m_first, p_output.m_second};
        constexpr std::array<std::size_t, 3> widths{3, 6, 12};
        for (std::size_t buffer_index = 0; buffer_index < buffers.size(); ++buffer_index)
        {
            if (!buffers[buffer_index] || !p_count)
                continue;
            const auto buffer_start = reinterpret_cast<std::uintptr_t>(buffers[buffer_index]);
            if (p_count > (std::numeric_limits<std::uintptr_t>::max() - buffer_start) /
                            (widths[buffer_index] * sizeof(double)))
                throw std::invalid_argument("Output array exceeds the addressable range");
            const auto buffer_end = buffer_start + p_count * widths[buffer_index] * sizeof(double);
            for (std::size_t other_buffer_index = 0; other_buffer_index < buffers.size(); ++other_buffer_index)
            {
                const auto other_start = reinterpret_cast<std::uintptr_t>(buffers[other_buffer_index]);
                if (buffer_index != other_buffer_index && buffers[other_buffer_index] &&
                    buffer_start <= other_start && other_start < buffer_end)
                    throw std::invalid_argument("Evaluation output arrays overlap");
            }
        }
        if (p_output.m_second)
            return cpgeo::EvaluationOrder::second;
        if (p_output.m_first)
            return cpgeo::EvaluationOrder::first;
        return cpgeo::EvaluationOrder::position;
    }

    /// Writes kernel evaluation arrays to their C row-major destinations.
    /// @param[in] p_data Completed kernel result.
    /// @param[in] p_output Caller-owned buffers sized for the requested order.
    void write_evaluation(const cpgeo::EvaluationResult &p_data, const cpgeo_evaluation_result p_output)
    {
        for (std::size_t query_index = 0; query_index < p_data.m_positions.size(); ++query_index)
            std::copy_n(p_data.m_positions[query_index].begin(), 3, p_output.m_positions + 3 * query_index);
        for (std::size_t query_index = 0; query_index < p_data.m_first.size(); ++query_index)
            for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis)
                std::copy_n(p_data.m_first[query_index][coordinate_axis].begin(), 2,
                            p_output.m_first + 6 * query_index + 2 * coordinate_axis);
        for (std::size_t query_index = 0; query_index < p_data.m_second.size(); ++query_index)
            for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis)
                for (int parameter_axis = 0; parameter_axis < 2; ++parameter_axis)
                    std::copy_n(p_data.m_second[query_index][coordinate_axis][parameter_axis].begin(), 2,
                                p_output.m_second + 12 * query_index + 4 * coordinate_axis + 2 * parameter_axis);
    }

    /// Creates the owning C view of a completed sparse basis query.
    /// @param[in] p_basis Sparse kernel arrays transferred into the result.
    /// @return A result released by cpgeo_basis_value_destroy.
    const cpgeo_basis_value *publish_basis(cpgeo::BasisValue p_basis)
    {
        auto result = std::make_unique<OwnedBasis>();
        result->m_storage = std::move(p_basis);
        const auto &basis_storage = result->m_storage;
        static_cast<cpgeo_basis_value &>(*result) = {
            basis_storage.query_count(),
            basis_storage.nonzero_count(),
            basis_storage.m_query_point_offsets.data(),
            basis_storage.m_control_indices.data(),
            basis_storage.m_value.data(),
            basis_storage.m_first.empty() ? nullptr : basis_storage.m_first.data(),
            basis_storage.m_second.empty() ? nullptr : basis_storage.m_second.data()};
        return result.release();
    }
} // namespace

cpgeo_status cpgeo_surface_create(const cpgeo_mesh *p_control_mesh, const cpgeo_surface_options *p_options,
                                  cpgeo_surface **p_out_surface)
{
    return cpgeo_surface_create_with_reference(p_control_mesh, p_options, nullptr, p_out_surface);
}

cpgeo_status cpgeo_surface_create_with_reference(const cpgeo_mesh *p_control_mesh,
    const cpgeo_surface_options *p_options, const double *p_reference_nodes, cpgeo_surface **p_out_surface)
{
    return guarded([&]
                   {
        require(p_out_surface);
        *p_out_surface = nullptr;
        auto controls = read_mesh(p_control_mesh);
        cpgeo::SurfaceOptions settings =
            p_options ? cpgeo::SurfaceOptions{p_options->m_influence_count} : cpgeo::SurfaceOptions{};
        if (p_options && p_options->m_constraints)
            settings.m_constraints = symmetry_group_options(*p_options->m_constraints);
        cpgeo::SymmetryMap restored;
        if (p_options && p_options->m_restored_map)
        {
            const auto &map = *p_options->m_restored_map;
            restored = {read_rows<3>(map.m_relations, map.m_relation_count),
                        read_rows<12>(map.m_transforms, map.m_transform_count), map.m_fixed_count};
        }
        auto nodes = read_rows<3>(p_reference_nodes, p_reference_nodes ? controls.m_vertices.size() : 0);
        *p_out_surface = new cpgeo_surface{cpgeo::CPGEO(std::move(controls), settings, std::move(restored), std::move(nodes))}; });
}

cpgeo_status cpgeo_surface_save(const cpgeo_surface *p_surface, const char *p_path)
{
    return guarded<CPGEO_IO_ERROR>([&] {
        require(p_surface);
        p_surface->m_model.save(native_path(p_path));
    });
}

cpgeo_status cpgeo_surface_load(const char *p_path, cpgeo_surface **p_out_surface)
{
    return guarded<CPGEO_IO_ERROR>([&] {
        require(p_out_surface);
        *p_out_surface = nullptr;
        *p_out_surface = new cpgeo_surface{cpgeo::CPGEO::load(native_path(p_path))};
    });
}

cpgeo_status cpgeo_surface_serialize(const cpgeo_surface *p_surface, const cpgeo_buffer **p_out_buffer)
{
    return guarded([&] {
        require(p_out_buffer);
        *p_out_buffer = nullptr;
        require(p_surface);
        auto result = std::make_unique<OwnedBuffer>();
        result->m_bytes = p_surface->m_model.save();
        result->m_size = result->m_bytes.size();
        result->m_data = result->m_bytes.data();
        *p_out_buffer = result.release();
    });
}

cpgeo_status cpgeo_surface_deserialize(const void *p_data, size_t p_size, cpgeo_surface **p_out_surface)
{
    return guarded([&] {
        require(p_out_surface);
        *p_out_surface = nullptr;
        require(p_data);
        if (!p_size || p_size > std::vector<std::uint8_t>().max_size())
            throw std::invalid_argument("Invalid model buffer size");
        const std::span bytes(static_cast<const std::uint8_t *>(p_data), p_size);
        *p_out_surface = new cpgeo_surface{cpgeo::CPGEO::load(bytes)};
    });
}

void cpgeo_buffer_destroy(const cpgeo_buffer *p_buffer)
{
    delete static_cast<const OwnedBuffer *>(p_buffer);
}

void cpgeo_surface_destroy(cpgeo_surface *p_surface)
{
    delete p_surface;
}

cpgeo_status cpgeo_surface_fixed_control_indices(const cpgeo_surface *p_surface, int32_t *p_indices,
                                                size_t p_capacity, size_t *p_count)
{
    return guarded([&] {
        require(p_surface);
        require(p_count);
        const auto indices = p_surface->m_model.fixed_control_indices();
        *p_count = indices.size();
        if (p_indices)
        {
            if (p_capacity < indices.size())
                throw std::invalid_argument("Insufficient fixed-index capacity");
            std::ranges::copy(indices, p_indices);
        }
    });
}

cpgeo_status cpgeo_surface_set_control_points(cpgeo_surface *p_surface, const double *p_control_points, size_t p_point_count, bool p_force)
{
    return guarded([&]
                   {
        require(p_surface);
        p_surface->m_model.set_control_points(read_rows<3>(p_control_points, p_point_count), p_force); });
}

cpgeo_status cpgeo_snapshot_create(const cpgeo_surface *p_surface, const cpgeo_snapshot **p_out_snapshot)
{
    return guarded([&]
                   {
        require(p_out_snapshot);
        *p_out_snapshot = nullptr;
        require(p_surface);
        auto snapshot = p_surface->m_model.snapshot();
        auto result = std::make_unique<OwnedSnapshot>();
        result->m_vertices = flatten(snapshot.m_control_mesh.m_vertices);
        result->m_faces = flatten(snapshot.m_control_mesh.m_topology.triangles());
        result->m_knots = flatten(snapshot.m_reference_nodes);
        result->m_radii = std::move(snapshot.m_thresholds);
        const auto &map = snapshot.m_symmetry;
        result->m_groups = flatten(map.m_relations);
        result->m_transforms = flatten(map.m_transforms);
        result->m_symmetry = {map.m_relations.size(), result->m_groups.get(), map.m_transforms.size(),
                              result->m_transforms.get(), map.m_fixed_count};
        result->m_control_mesh = {snapshot.m_control_mesh.m_vertices.size(), result->m_vertices.get(),
                                snapshot.m_control_mesh.m_topology.triangles().size(), result->m_faces.get()};
        result->m_reference_nodes = result->m_knots.get();
        result->m_thresholds = result->m_radii.data();
        auto &source = snapshot.m_options.m_constraints;
        auto &constraints = result->m_constraints;
        result->m_generators = flatten(source.m_generators);
        result->m_fixed = std::move(source.m_fixed_control_indices);
        constraints.m_generators = result->m_generators.get();
        constraints.m_generator_count = source.m_generators.size();
        constraints.m_fixed_control_indices = result->m_fixed.data();
        constraints.m_fixed_count = result->m_fixed.size();
        constraints.m_spacing = source.m_spacing;
        constraints.m_min_triangle_angle_degrees = source.m_min_triangle_angle_degrees;
        constraints.m_max_normal_angle_degrees = source.m_max_normal_angle_degrees;
        std::ranges::copy(source.m_primary_direction, constraints.m_primary_direction);
        result->m_options = {snapshot.m_options.m_influence_count, &constraints,
                             map.m_relations.empty() ? nullptr : &result->m_symmetry};
        *p_out_snapshot = result.release(); });
}

void cpgeo_snapshot_destroy(const cpgeo_snapshot *p_snapshot)
{
    delete static_cast<const OwnedSnapshot *>(p_snapshot);
}

cpgeo_status cpgeo_surface_export_html(const cpgeo_surface *p_surface, const cpgeo_html **p_out_html)
{
    return guarded([&] {
        require(p_out_html);
        *p_out_html = nullptr;
        require(p_surface);
        auto result = std::make_unique<OwnedHtml>();
        result->m_document = p_surface->m_model.export_html();
        result->m_size = result->m_document.size();
        result->m_data = result->m_document.data();
        *p_out_html = result.release();
    });
}

void cpgeo_html_destroy(const cpgeo_html *p_html)
{
    delete static_cast<const OwnedHtml *>(p_html);
}

void cpgeo_basis_value_destroy(const cpgeo_basis_value *p_basis)
{
    delete static_cast<const OwnedBasis *>(p_basis);
}

cpgeo_status cpgeo_reference_to_uv(const double *p_reference_points, size_t p_point_count, double *p_out_uv_points)
{
    return guarded([&]
                   {
        if (p_point_count)
            require(p_out_uv_points);
        const auto chart_coordinates = cpgeo::reference_to_uv(read_rows<3>(p_reference_points, p_point_count));
        for (std::size_t query_index = 0; query_index < p_point_count; ++query_index)
            std::copy_n(chart_coordinates[query_index].begin(), 2, p_out_uv_points + 2 * query_index); });
}

cpgeo_status cpgeo_uv_to_reference(const double *p_uv_points, size_t p_point_count, cpgeo_evaluation_result p_reference_output)
{
    return guarded([&]
                   {
        const auto order = output_order(p_reference_output, p_point_count);
        write_evaluation(cpgeo::uv_to_reference(read_rows<2>(p_uv_points, p_point_count), order), p_reference_output); });
}

cpgeo_status cpgeo_surface_evaluate_reference(const cpgeo_surface *p_surface, const double *p_reference_points, size_t p_point_count,
                                              cpgeo_evaluation_result p_result)
{
    return guarded([&]
                   {
        require(p_surface);
        const auto order = output_order(p_result, p_point_count);
        write_evaluation(p_surface->m_model.evaluate_reference(read_rows<3>(p_reference_points, p_point_count), order), p_result); });
}

cpgeo_status cpgeo_surface_basis_reference(const cpgeo_surface *p_surface, const double *p_reference_points, size_t p_point_count,
                                           cpgeo_basis_order p_order, const cpgeo_basis_value **p_out_basis)
{
    return guarded([&]
                   {
        require(p_out_basis);
        *p_out_basis = nullptr;
        require(p_surface);
        const auto highest = basis_order(p_order);
        *p_out_basis = publish_basis(p_surface->m_model.basis_reference(read_rows<3>(p_reference_points, p_point_count), highest)); });
}

cpgeo_status cpgeo_surface_evaluate_uv(const cpgeo_surface *p_surface, const double *p_uv_points, size_t p_point_count,
                                       cpgeo_evaluation_result p_result)
{
    return guarded([&]
                   {
        require(p_surface);
        const auto order = output_order(p_result, p_point_count);
        write_evaluation(p_surface->m_model.evaluate_uv(read_rows<2>(p_uv_points, p_point_count), order), p_result); });
}

cpgeo_status cpgeo_surface_basis_uv(const cpgeo_surface *p_surface, const double *p_uv_points, size_t p_point_count,
                                    cpgeo_basis_order p_order, const cpgeo_basis_value **p_out_basis)
{
    return guarded([&]
                   {
        require(p_out_basis);
        *p_out_basis = nullptr;
        require(p_surface);
        const auto highest = basis_order(p_order);
        *p_out_basis = publish_basis(p_surface->m_model.basis_uv(read_rows<2>(p_uv_points, p_point_count), highest)); });
}

void cpgeo_mesh_destroy(const cpgeo_mesh *p_mesh)
{
    if (!p_mesh)
        return;
    delete[] p_mesh->m_vertices;
    delete[] p_mesh->m_triangles;
    delete p_mesh;
}

void cpgeo_symmetric_mesh_destroy(const cpgeo_symmetric_mesh *p_mesh)
{
    if (!p_mesh)
        return;
    delete[] p_mesh->m_mesh.m_vertices;
    delete[] p_mesh->m_mesh.m_triangles;
    delete[] p_mesh->m_correspondence.m_relations;
    delete[] p_mesh->m_correspondence.m_transforms;
    delete p_mesh;
}

void cpgeo_spline_fit_destroy(const cpgeo_spline_fit *p_fit)
{
    if (!p_fit)
        return;
    for (size_t patch_index = 0; patch_index < p_fit->m_patch_count; ++patch_index)
    {
        delete[] p_fit->m_patches[patch_index].m_u_breaks;
        delete[] p_fit->m_patches[patch_index].m_v_breaks;
        delete[] p_fit->m_patches[patch_index].m_poles;
    }
    delete[] p_fit->m_patches;
    delete p_fit->m_chart;
    delete p_fit;
}

namespace
{
    /// Use the same fitting parameters for independent fits and direct STEP export.
    cpgeo::FitOptions fit_options(const cpgeo_fit_options *p_options)
    {
        constexpr cpgeo_fit_options defaults = CPGEO_FIT_OPTIONS_INIT;
        const auto &options = p_options ? *p_options : defaults;
        return {options.m_tolerance, options.m_max_spans, options.m_target_nodes};
    }

    /// Copies a kernel vector to an independently owned ABI result array.
    template <class ElementType>
    std::unique_ptr<ElementType[]> copy_array(const std::vector<ElementType> &p_values)
    {
        auto result = std::make_unique<ElementType[]>(p_values.size());
        std::copy(p_values.begin(), p_values.end(), result.get());
        return result;
    }

    /// Transfers mesh coordinates and indices to an owning C descriptor.
    cpgeo_mesh owned_mesh(const cpgeo::TriangleMesh &p_mesh)
    {
        p_mesh.m_topology.validate();
        auto vertices = flatten(p_mesh.m_vertices);
        auto faces = flatten(p_mesh.m_topology.triangles());
        return {p_mesh.m_vertices.size(), vertices.release(), p_mesh.m_topology.triangles().size(), faces.release()};
    }

    cpgeo_status sample(const cpgeo_surface *p_surface, const cpgeo_sampling_options *p_options,
                        const double *p_nodes, size_t p_count, size_t p_fixed, const cpgeo_mesh **p_out_mesh,
                        bool p_physical)
    {
        return guarded([&]
                       {
            require(p_out_mesh);
            *p_out_mesh = nullptr;
            require(p_surface);
            const cpgeo_sampling_options defaults = CPGEO_SAMPLING_OPTIONS_INIT;
            const auto &sampling_options = p_options ? *p_options : defaults;
            const auto seeds = read_rows<3>(p_nodes, p_count);
            const cpgeo::SamplingOptions settings{sampling_options.m_seed_size,
                                                  sampling_options.m_smoothing_sweeps};
            const auto mesh = p_physical ? p_surface->m_model.sample_mesh(settings, seeds, p_fixed)
                                       : p_surface->m_model.sample_reference_mesh(settings, seeds, p_fixed);
            *p_out_mesh = new cpgeo_mesh(owned_mesh(mesh)); });
    }

    /// Copies group parameters from a borrowed C descriptor into kernel storage.
    /// @param[in] p_group Finite affine generators, spacing and input fixed indices.
    /// @return Native group parameters.
    cpgeo::SymmetryGroup symmetry_group_options(const cpgeo_symmetry_group &p_group)
    {
        if (p_group.m_fixed_count)
            require(p_group.m_fixed_control_indices);
        const std::span<const cpgeo::Index> fixed(p_group.m_fixed_control_indices, p_group.m_fixed_count);
        cpgeo::SymmetryGroup group;
        group.m_spacing = p_group.m_spacing;
        group.m_min_triangle_angle_degrees = p_group.m_min_triangle_angle_degrees;
        group.m_max_normal_angle_degrees = p_group.m_max_normal_angle_degrees;
        group.m_fixed_control_indices.assign(fixed.begin(), fixed.end());
        std::ranges::copy(p_group.m_primary_direction, group.m_primary_direction.begin());
        group.m_generators = read_rows<12>(p_group.m_generators, p_group.m_generator_count);
        return group;
    }

    const cpgeo_symmetric_mesh *owned_preview(const cpgeo::SymmetricMesh &p_preview)
    {
        auto result = std::make_unique<cpgeo_symmetric_mesh>();
        const auto &map = p_preview.m_correspondence;
        auto relations = flatten(map.m_relations);
        auto transforms = flatten(map.m_transforms);
        result->m_mesh = owned_mesh(p_preview.m_mesh);
        result->m_correspondence = {map.m_relations.size(), relations.release(), map.m_transforms.size(),
                                    transforms.release(), map.m_fixed_count};
        return result.release();
    }
} // namespace

cpgeo_status cpgeo_surface_sample_mesh(const cpgeo_surface *p_surface, const cpgeo_sampling_options *p_options,
                                       const double *p_initial_nodes, size_t p_node_count, size_t p_fixed_count,
                                       const cpgeo_mesh **p_out_mesh)
{
    return sample(p_surface, p_options, p_initial_nodes, p_node_count, p_fixed_count, p_out_mesh, true);
}
cpgeo_status cpgeo_surface_sample_reference_mesh(const cpgeo_surface *p_surface,
                                                 const cpgeo_sampling_options *p_options, const double *p_initial_nodes,
                                                 size_t p_node_count, size_t p_fixed_count, const cpgeo_mesh **p_out_mesh)
{
    return sample(p_surface, p_options, p_initial_nodes, p_node_count, p_fixed_count, p_out_mesh, false);
}
cpgeo_status cpgeo_surface_reconstruct(cpgeo_surface *p_surface, const cpgeo_reconstruction_options *p_options)
{
    return guarded([&] {
        require(p_surface);
        const cpgeo_reconstruction_options defaults = CPGEO_RECONSTRUCTION_OPTIONS_INIT;
        const auto &reconstruction_options = p_options ? *p_options : defaults;
        if (reconstruction_options.m_fit_controls != 0 && reconstruction_options.m_fit_controls != 1)
            throw std::invalid_argument("Invalid fitting switch");
        p_surface->m_model.reconstruct(
            {{reconstruction_options.m_sampling.m_seed_size, reconstruction_options.m_sampling.m_smoothing_sweeps},
             reconstruction_options.m_fit_controls == 1,
             reconstruction_options.m_matching_alpha}); });
}
cpgeo_status cpgeo_symmetry_mirror_axis(const cpgeo_axis p_axis, const double p_offset, double *const p_out_generator)
{
    return guarded([&] {
        require(p_out_generator);
        const auto matrix = cpgeo::utils::symmetry_mirror_axis(static_cast<std::size_t>(p_axis), p_offset);
        std::ranges::copy(matrix, p_out_generator);
    });
}

cpgeo_status cpgeo_symmetry_mirror_plane(const double *const p_normal, const double p_offset,
                                         double *const p_out_generator)
{
    return guarded([&] {
        require(p_out_generator);
        const auto normal = read_rows<3>(p_normal, 1).front();
        const auto matrix = cpgeo::utils::symmetry_mirror_plane(normal, p_offset);
        std::ranges::copy(matrix, p_out_generator);
    });
}

cpgeo_status cpgeo_symmetry_rotation_axis(const cpgeo_axis p_axis, const double *const p_point,
                                          const size_t p_periods, double *const p_out_generator)
{
    return guarded([&] {
        require(p_out_generator);
        const auto point = p_point ? read_rows<3>(p_point, 1).front() : cpgeo::Point3{};
        const auto matrix = cpgeo::utils::symmetry_rotation_axis(static_cast<std::size_t>(p_axis), point, p_periods);
        std::ranges::copy(matrix, p_out_generator);
    });
}

cpgeo_status cpgeo_symmetry_rotation(const double *const p_direction, const double *const p_point,
                                     const size_t p_periods, double *const p_out_generator)
{
    return guarded([&] {
        require(p_out_generator);
        const auto direction = read_rows<3>(p_direction, 1).front();
        const auto point = p_point ? read_rows<3>(p_point, 1).front() : cpgeo::Point3{};
        const auto matrix = cpgeo::utils::symmetry_rotation(direction, point, p_periods);
        std::ranges::copy(matrix, p_out_generator);
    });
}

cpgeo_status cpgeo_surface_symmetry_preview(const cpgeo_surface *p_surface, const cpgeo_symmetry_group *p_group,
                                             const cpgeo_symmetric_mesh **p_out_mesh)
{
    return guarded([&] {
        require(p_out_mesh);
        *p_out_mesh = nullptr;
        require(p_surface);
        require(p_group);
        *p_out_mesh = owned_preview(p_surface->m_model.symmetry_preview(symmetry_group_options(*p_group)));
    });
}

cpgeo_status cpgeo_surface_symmetry_apply(cpgeo_surface *p_surface, const cpgeo_symmetry_group *p_group)
{
    return guarded([&] {
        require(p_surface);
        require(p_group);
        p_surface->m_model.symmetry_apply(symmetry_group_options(*p_group));
    });
}

cpgeo_status cpgeo_surface_fit_spline_patches(const cpgeo_surface *p_surface, const cpgeo_fit_options *p_options,
                                              const cpgeo_spline_fit **p_out_fit)
{
    return guarded([&] {
        require(p_out_fit);
        *p_out_fit = nullptr;
        require(p_surface);
        const auto fit = p_surface->m_model.fit_spline_patches(fit_options(p_options));
        std::unique_ptr<cpgeo_spline_fit, decltype(&cpgeo_spline_fit_destroy)> result(new cpgeo_spline_fit{},
                                                                                      cpgeo_spline_fit_destroy);
        auto patches = new cpgeo_spline_patch[fit.m_patches.size()]{};
        result->m_patches = patches;
        result->m_patch_count = fit.m_patches.size();
        result->m_max_error = fit.m_max_error;
        result->m_rms_error = fit.m_rms_error;
        result->m_max_seam_angle_deg = fit.m_max_seam_angle_deg;
        if (fit.m_chart)
        {
            const auto &axial_frame = *fit.m_chart;
            auto chart = new cpgeo_axial_chart{};
            result->m_chart = chart;
            std::copy_n(axial_frame.m_north.begin(), 3, chart->m_north);
            std::copy_n(axial_frame.m_tangent.begin(), 3, chart->m_tangent);
            std::copy_n(axial_frame.m_bitangent.begin(), 3, chart->m_bitangent);
            chart->m_inverse_pole = axial_frame.m_inverse_pole;
            chart->m_north_radius = axial_frame.m_north_radius;
            chart->m_south_radius = axial_frame.m_south_radius;
        }
        for (std::size_t patch_index = 0; patch_index < fit.m_patches.size(); ++patch_index)
        {
            const auto &source_patch = fit.m_patches[patch_index];
            auto &output_patch = patches[patch_index];
            output_patch.m_u_break_count = source_patch.m_u_breaks.size();
            output_patch.m_v_break_count = source_patch.m_v_breaks.size();
            output_patch.m_u_breaks = copy_array(source_patch.m_u_breaks).release();
            output_patch.m_v_breaks = copy_array(source_patch.m_v_breaks).release();
            output_patch.m_poles = flatten(source_patch.m_poles).release();
            output_patch.m_root_face = source_patch.m_root_face;
            output_patch.m_source_node_count = source_patch.m_source_node_count;
            std::copy_n(source_patch.m_bounds.begin(), 4, output_patch.m_bounds);
        }
        *p_out_fit = result.release();
    });
}

cpgeo_status cpgeo_surface_export_step(const cpgeo_surface *p_surface, const char *p_path,
                                        const cpgeo_fit_options *p_options)
{
    return guarded<CPGEO_IO_ERROR>([&] {
        require(p_surface);
        p_surface->m_model.export_step(native_path(p_path), fit_options(p_options));
    });
}

cpgeo_status cpgeo_spline_fit_write_step(const cpgeo_spline_fit *p_fit, const char *p_path)
{
    return guarded<CPGEO_IO_ERROR>([&] {
        require(p_fit);
        const auto path = native_path(p_path);
        std::vector<cpgeo::SplinePatch> patches;
        if (!p_fit->m_patch_count || p_fit->m_patch_count > patches.max_size())
            throw std::invalid_argument("Invalid spline patch count");
        require(p_fit->m_patches);
        patches.reserve(p_fit->m_patch_count);
        for (const auto &source : std::span(p_fit->m_patches, p_fit->m_patch_count))
        {
            const auto u_count = source.m_u_break_count;
            const auto v_count = source.m_v_break_count;
            if (u_count < 2 || u_count > 129 || v_count < 2 || v_count > 129)
                throw std::invalid_argument("Invalid bicubic break count");
            require(source.m_u_breaks);
            require(source.m_v_breaks);
            patches.push_back({{source.m_u_breaks, source.m_u_breaks + u_count},
                               {source.m_v_breaks, source.m_v_breaks + v_count},
                               read_rows<3>(source.m_poles, (u_count + 2) * (v_count + 2))});
        }
        cpgeo::detail::SplineExporter::write_step(patches, path);
    });
}

cpgeo_status cpgeo_triangulate_reference(const double *p_nodes, size_t p_node_count, const cpgeo_mesh **p_out_mesh)
{
    return guarded([&]
                   {
        require(p_out_mesh);
        *p_out_mesh = nullptr;
        auto points = read_rows<3>(p_nodes, p_node_count);
        auto faces = cpgeo::utils::triangulate_unit_sphere(points);
        *p_out_mesh = new cpgeo_mesh(owned_mesh({std::move(points), std::move(faces)})); });
}
cpgeo_status cpgeo_optimize_mesh_edges(const cpgeo_mesh *p_mesh, size_t p_max_iterations, const cpgeo_mesh **p_out_mesh)
{
    return guarded([&]
                   {
        require(p_out_mesh);
        *p_out_mesh = nullptr;
        auto mesh = read_mesh(p_mesh);
        cpgeo::utils::optimize_edge_flips(mesh.m_vertices, mesh.m_topology, p_max_iterations);
        *p_out_mesh = new cpgeo_mesh(owned_mesh(mesh)); });
}
