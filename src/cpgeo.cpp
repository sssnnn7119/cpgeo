#include <cpgeo.h>
#include "runtime.h"
#include "surface.h"
#include <algorithm>
#include <limits>
#include <memory>
#include <stdexcept>

uint32_t cpgeo_abi_version(void)
{
    return CPGEO_ABI_VERSION;
}

cpgeo_status cpgeo_set_max_threads(const size_t max_threads)
{
    cpgeo::set_max_threads(max_threads);
    return CPGEO_OK;
}

cpgeo_status cpgeo_get_max_threads(size_t *const out_max_threads)
{
    if (!out_max_threads)
        return CPGEO_INVALID_ARGUMENT;
    *out_max_threads = cpgeo::get_max_threads();
    return CPGEO_OK;
}

struct cpgeo_surface
{
    cpgeo::Surface model;
};

namespace
{
    // Each C result is the public base of an owning allocation. Its pointers are
    // published only after the backing vectors reach their final addresses.
    struct OwnedSnapshot : cpgeo_snapshot
    {
        std::vector<double> vertices, knots, radii;
        std::vector<int32_t> faces, groups;
    };

    struct OwnedBasis : cpgeo_basis_value
    {
        cpgeo::BasisValue storage;
    };

    /// Translates a complete adapter operation into a public status.
    /// @param[in] operation Validates input, performs the call and commits its output.
    /// @return C status corresponding to the operation's result.
    template <class Function> cpgeo_status guarded(const Function &operation) noexcept
    {
        try {
            operation();
            return CPGEO_OK;
        }
        catch (const std::invalid_argument &) {
            return CPGEO_INVALID_ARGUMENT;
        }
        catch (const std::length_error &) {
            return CPGEO_INVALID_ARGUMENT;
        }
        catch (const cpgeo::NumericalError &) {
            return CPGEO_NUMERICAL_FAILURE;
        }
        catch (const std::bad_alloc &) {
            return CPGEO_OUT_OF_MEMORY;
        }
        catch (...) {
            return CPGEO_INTERNAL_ERROR;
        }
    }

    /// Checks a required input or output address.
    /// @param[in] address Borrowed address from the C caller.
    template <class T> void require(T *const address)
    {
        if (!address)
            throw std::invalid_argument("Required pointer is NULL");
    }

    /// Copies a flat buffer into independent array objects for the kernel.
    /// @param[in] source Row-major input array, nullable for an empty batch.
    /// @param[in] count Number of complete rows.
    /// @return An owned vector in input order.
    template <std::size_t N, class T> auto read_rows(const T *const source, const std::size_t count)
    {
        std::vector<std::array<T, N>> rows;
        if (count > rows.max_size())
            throw std::length_error("Array exceeds the addressable size");
        if (count)
            require(source);
        rows.resize(count);
        for (std::size_t i = 0; i < count; ++i)
            std::copy_n(source + i * N, N, rows[i].begin());
        return rows;
    }

    /// Copies control mesh buffers into kernel storage.
    /// @param[in] mesh Mesh descriptor borrowed for this call.
    /// @return An owned physical control mesh.
    cpgeo::TriangleMesh read_mesh(const cpgeo_mesh *const mesh)
    {
        require(mesh);
        constexpr auto max_index = std::size_t(std::numeric_limits<cpgeo::Index>::max());
        if (mesh->vertex_count > max_index || mesh->triangle_count > max_index / 3)
            throw std::length_error("Control mesh exceeds the half-edge index range");
        return {read_rows<3>(mesh->vertices, mesh->vertex_count),
                read_rows<3>(mesh->triangles, mesh->triangle_count)};
    }

    /// Flattens fixed-width rows into a contiguous C result buffer.
    /// @param[in] rows Source rows in kernel order.
    /// @return Owned scalars in row-major order.
    template <class T, std::size_t N> auto flatten(const std::vector<std::array<T, N>> &rows)
    {
        std::vector<T> values;
        if (rows.size() > values.max_size() / N)
            throw std::length_error("Result exceeds the addressable size");
        values.reserve(rows.size() * N);
        for (const auto &row : rows)
            values.insert(values.end(), row.begin(), row.end());
        return values;
    }

    /// Reads the full C enum representation, including invalid values supplied by C callers.
    /// @param[in] raw Requested basis order from the ABI.
    /// @return Corresponding cumulative kernel order.
    cpgeo::EvaluationOrder basis_order(const cpgeo_basis_order raw)
    {
        if (raw > CPGEO_BASIS_SECOND)
            throw std::invalid_argument("Invalid basis order");
        return static_cast<cpgeo::EvaluationOrder>(raw);
    }

    /// Deduces the cumulative evaluation order from caller-owned output buffers.
    /// @param[in] output Result buffer descriptor.
    /// @param[in] count Query count controlling required arrays.
    /// @return Highest requested derivative order.
    cpgeo::EvaluationOrder output_order(const cpgeo_evaluation_result output, const size_t count)
    {
        if (count && (!output.positions || (output.second && !output.first)))
            throw std::invalid_argument("Incomplete evaluation buffers");
        // Compare ranges as addresses, including when outputs belong to unrelated allocations.
        const std::array<double *, 3> buffers{output.positions, output.first, output.second};
        constexpr std::array<std::size_t, 3> widths{3, 6, 12};
        for (std::size_t i = 0; i < buffers.size(); ++i) {
            if (!buffers[i] || !count)
                continue;
            const auto begin = reinterpret_cast<std::uintptr_t>(buffers[i]);
            if (count > (std::numeric_limits<std::uintptr_t>::max() - begin) / (widths[i] * sizeof(double)))
                throw std::invalid_argument("Output array exceeds the addressable range");
            const auto end = begin + count * widths[i] * sizeof(double);
            for (std::size_t j = 0; j < buffers.size(); ++j) {
                const auto other = reinterpret_cast<std::uintptr_t>(buffers[j]);
                if (i != j && buffers[j] && begin <= other && other < end)
                    throw std::invalid_argument("Evaluation output arrays overlap");
            }
        }
        if (output.second)
            return cpgeo::EvaluationOrder::second;
        if (output.first)
            return cpgeo::EvaluationOrder::first;
        return cpgeo::EvaluationOrder::position;
    }

    /// Writes kernel evaluation arrays to their C row-major destinations.
    /// @param[in] data Completed kernel result.
    /// @param[in] output Caller-owned buffers sized for the requested order.
    void write_evaluation(const cpgeo::EvaluationResult &data, const cpgeo_evaluation_result output)
    {
        for (std::size_t i = 0; i < data.positions.size(); ++i)
            std::copy_n(data.positions[i].begin(), 3, output.positions + 3 * i);
        for (std::size_t i = 0; i < data.first.size(); ++i)
            for (int d = 0; d < 3; ++d)
                std::copy_n(data.first[i][d].begin(), 2, output.first + 6 * i + 2 * d);
        for (std::size_t i = 0; i < data.second.size(); ++i)
            for (int d = 0; d < 3; ++d)
                for (int a = 0; a < 2; ++a)
                    std::copy_n(data.second[i][d][a].begin(), 2, output.second + 12 * i + 4 * d + 2 * a);
    }

    /// Creates the owning C view of a completed sparse basis query.
    /// @param[in] basis Sparse kernel arrays transferred into the result.
    /// @return A result released by cpgeo_basis_value_destroy.
    const cpgeo_basis_value *publish_basis(cpgeo::BasisValue basis)
    {
        auto result = std::make_unique<OwnedBasis>();
        result->storage = std::move(basis);
        const auto &s = result->storage;
        static_cast<cpgeo_basis_value &>(*result) = {s.query_count(),
                                                     s.nonzero_count(),
                                                     s.query_point_offsets.data(),
                                                     s.control_indices.data(),
                                                     s.value.data(),
                                                     s.first.empty() ? nullptr : s.first.data(),
                                                     s.second.empty() ? nullptr : s.second.data()};
        return result.release();
    }
} // namespace

cpgeo_status cpgeo_surface_create(const cpgeo_mesh *mesh, const cpgeo_surface_options *options,
                                  cpgeo_surface **out_surface)
{
    return guarded([&] {
        require(out_surface);
        *out_surface = nullptr;
        const auto controls = read_mesh(mesh);
        const cpgeo::SurfaceOptions settings =
            options ? cpgeo::SurfaceOptions{options->influence_count} : cpgeo::SurfaceOptions{};
        *out_surface = new cpgeo_surface{cpgeo::Surface({controls.vertices, controls.triangles}, settings)};
    });
}

void cpgeo_surface_destroy(cpgeo_surface *surface)
{
    delete surface;
}

cpgeo_status cpgeo_surface_replace_control_mesh(cpgeo_surface *surface, const cpgeo_mesh *mesh)
{
    return guarded([&] {
        require(surface);
        const auto controls = read_mesh(mesh);
        surface->model.replace_control_mesh({controls.vertices, controls.triangles});
    });
}

cpgeo_status cpgeo_surface_set_control_points(cpgeo_surface *surface, const double *points, size_t count)
{
    return guarded([&] {
        require(surface);
        surface->model.set_control_points(read_rows<3>(points, count));
    });
}

cpgeo_status cpgeo_snapshot_create(const cpgeo_surface *surface, const cpgeo_snapshot **output)
{
    return guarded([&] {
        require(output);
        *output = nullptr;
        require(surface);
        auto snapshot = surface->model.snapshot();
        auto result = std::make_unique<OwnedSnapshot>();
        result->vertices = flatten(snapshot.control_mesh.vertices);
        result->faces = flatten(snapshot.control_mesh.triangles);
        result->knots = flatten(snapshot.reference_nodes);
        result->radii = std::move(snapshot.thresholds);
        result->symmetry.row_count = snapshot.symmetry.row_count();
        result->symmetry.column_count = snapshot.symmetry.column_count;
        result->groups = std::move(snapshot.symmetry.control_point_indices);
        result->symmetry.control_point_indices = result->groups.data();
        result->control_mesh = {snapshot.control_mesh.vertices.size(), result->vertices.data(),
                                snapshot.control_mesh.triangles.size(), result->faces.data()};
        result->reference_nodes = result->knots.data();
        result->thresholds = result->radii.data();
        result->options = {snapshot.options.influence_count};
        *output = result.release();
    });
}

void cpgeo_snapshot_destroy(const cpgeo_snapshot *snapshot)
{
    delete static_cast<const OwnedSnapshot *>(snapshot);
}

void cpgeo_basis_value_destroy(const cpgeo_basis_value *basis)
{
    delete static_cast<const OwnedBasis *>(basis);
}

cpgeo_status cpgeo_reference_to_uv(const double *points, size_t count, double *output)
{
    return guarded([&] {
        if (count)
            require(output);
        const auto uv = cpgeo::reference_to_uv(read_rows<3>(points, count));
        for (std::size_t i = 0; i < count; ++i)
            std::copy_n(uv[i].begin(), 2, output + 2 * i);
    });
}

cpgeo_status cpgeo_uv_to_reference(const double *points, size_t count, cpgeo_evaluation_result output)
{
    return guarded([&] {
        const auto order = output_order(output, count);
        write_evaluation(cpgeo::uv_to_reference(read_rows<2>(points, count), order), output);
    });
}

cpgeo_status cpgeo_surface_evaluate_reference(const cpgeo_surface *surface, const double *points, size_t count,
                                              cpgeo_evaluation_result output)
{
    return guarded([&] {
        require(surface);
        const auto order = output_order(output, count);
        write_evaluation(surface->model.evaluate_reference(read_rows<3>(points, count), order), output);
    });
}

cpgeo_status cpgeo_surface_basis_reference(const cpgeo_surface *surface, const double *points, size_t count,
                                           cpgeo_basis_order order, const cpgeo_basis_value **output)
{
    return guarded([&] {
        require(output);
        *output = nullptr;
        require(surface);
        const auto highest = basis_order(order);
        *output = publish_basis(surface->model.basis_reference(read_rows<3>(points, count), highest));
    });
}

cpgeo_status cpgeo_surface_evaluate_uv(const cpgeo_surface *surface, const double *points, size_t count,
                                       cpgeo_evaluation_result output)
{
    return guarded([&] {
        require(surface);
        const auto order = output_order(output, count);
        write_evaluation(surface->model.evaluate_uv(read_rows<2>(points, count), order), output);
    });
}

cpgeo_status cpgeo_surface_basis_uv(const cpgeo_surface *surface, const double *points, size_t count,
                                    cpgeo_basis_order order, const cpgeo_basis_value **output)
{
    return guarded([&] {
        require(output);
        *output = nullptr;
        require(surface);
        const auto highest = basis_order(order);
        *output = publish_basis(surface->model.basis_uv(read_rows<2>(points, count), highest));
    });
}

void cpgeo_mesh_destroy(const cpgeo_mesh *mesh)
{
    if (!mesh)
        return;
    delete[] mesh->vertices;
    delete[] mesh->triangles;
    delete mesh;
}

void cpgeo_symmetric_mesh_destroy(const cpgeo_symmetric_mesh *mesh)
{
    if (!mesh)
        return;
    delete[] mesh->mesh.vertices;
    delete[] mesh->mesh.triangles;
    delete[] mesh->correspondence.control_point_indices;
    delete mesh;
}

void cpgeo_spline_fit_destroy(const cpgeo_spline_fit *fit)
{
    if (!fit)
        return;
    for (size_t i = 0; i < fit->patch_count; ++i) {
        delete[] fit->patches[i].u_breaks;
        delete[] fit->patches[i].v_breaks;
        delete[] fit->patches[i].poles;
    }
    delete[] fit->patches;
    delete fit->chart;
    delete fit;
}
