#include <cpgeo.h>
#include "runtime.h"
#include "types/backend_unavailable_error.h"
#include "utils/surface_functions.h"
#include "utils/triangulation.h"
#include <cmath>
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
        catch (const cpgeo::BackendUnavailableError &) {
            return CPGEO_BACKEND_UNAVAILABLE;
        }
        catch (const std::filesystem::filesystem_error &) {
            return CPGEO_IO_ERROR;
        }
        catch (const std::ios_base::failure &) {
            return CPGEO_IO_ERROR;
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

namespace
{
    /// Copies a kernel vector to an independently owned ABI result array.
    template <class T> std::unique_ptr<T[]> copy_array(const std::vector<T> &values)
    {
        auto result = std::make_unique<T[]>(values.size());
        std::copy(values.begin(), values.end(), result.get());
        return result;
    }

    /// Transfers mesh coordinates and indices to an owning C descriptor.
    cpgeo_mesh owned_mesh(const cpgeo::TriangleMesh &mesh)
    {
        auto vertices = copy_array(flatten(mesh.vertices));
        auto faces = copy_array(flatten(mesh.triangles));
        return {mesh.vertices.size(), vertices.release(), mesh.triangles.size(), faces.release()};
    }

    cpgeo_status sample(const cpgeo_surface *surface, const cpgeo_sampling_options *options,
                        const double *nodes, size_t count, size_t fixed, const cpgeo_mesh **out, bool physical)
    {
        return guarded([&] {
            require(out);
            *out = nullptr;
            require(surface);
            const cpgeo_sampling_options defaults = CPGEO_SAMPLING_OPTIONS_INIT;
            const auto &o = options ? *options : defaults;
            const auto seeds = read_rows<3>(nodes, count);
            const cpgeo::SamplingOptions settings{o.seed_size, o.smoothing_sweeps};
            const auto mesh = physical ? surface->model.sample_mesh(settings, seeds, fixed)
                                       : surface->model.sample_reference_mesh(settings, seeds, fixed);
            *out = new cpgeo_mesh(owned_mesh(mesh));
        });
    }

    cpgeo::SymmetryMirrorOptions mirror_options(const cpgeo_symmetry_mirror_options *options)
    {
        if (!options)
            return {};
        if (options->plane < 0 || options->plane > 2 ||
            (options->keep_positive != 0 && options->keep_positive != 1))
            throw std::invalid_argument("Invalid mirror options");
        return {static_cast<cpgeo::MirrorPlane>(options->plane), options->plane_offset,
                options->keep_positive == 1};
    }

    cpgeo::SymmetryRotationalOptions rotation_options(const cpgeo_symmetry_rotational_options *options)
    {
        return options ? cpgeo::SymmetryRotationalOptions{options->periods}
                       : cpgeo::SymmetryRotationalOptions{};
    }

    const cpgeo_symmetric_mesh *owned_preview(const cpgeo::SymmetricMesh &preview)
    {
        auto result = std::make_unique<cpgeo_symmetric_mesh>();
        const auto &map = preview.correspondence;
        auto indices = copy_array(map.control_point_indices);
        result->mesh = owned_mesh(preview.mesh);
        result->correspondence = {map.row_count(), map.column_count, indices.release()};
        return result.release();
    }
} // namespace

cpgeo_status cpgeo_surface_sample_mesh(const cpgeo_surface *surface, const cpgeo_sampling_options *options,
                                       const double *nodes, size_t count, size_t fixed, const cpgeo_mesh **out)
{
    return sample(surface, options, nodes, count, fixed, out, true);
}
cpgeo_status cpgeo_surface_sample_reference_mesh(const cpgeo_surface *surface,
                                                 const cpgeo_sampling_options *options, const double *nodes,
                                                 size_t count, size_t fixed, const cpgeo_mesh **out)
{
    return sample(surface, options, nodes, count, fixed, out, false);
}
cpgeo_status cpgeo_surface_reconstruct(cpgeo_surface *surface, const cpgeo_reconstruction_options *options,
                                       const int32_t *fixed, size_t count, int32_t *out)
{
    return guarded([&] {
        require(surface);
        if (count)
        {
            require(out);
            require(fixed);
        }
        const cpgeo_reconstruction_options defaults = CPGEO_RECONSTRUCTION_OPTIONS_INIT;
        const auto &o = options ? *options : defaults;
        if (o.fit_controls != 0 && o.fit_controls != 1)
            throw std::invalid_argument("Invalid fitting switch");
        const auto indices = surface->model.reconstruct(
            {{o.sampling.seed_size, o.sampling.smoothing_sweeps}, o.fit_controls == 1, o.matching_alpha},
            {fixed, count});
        std::copy(indices.begin(), indices.end(), out);
    });
}
cpgeo_status cpgeo_surface_symmetry_mirror_preview(const cpgeo_surface *s,
                                                   const cpgeo_symmetry_mirror_options *o,
                                                   const cpgeo_symmetric_mesh **out)
{
    return guarded([&] {
        require(out);
        *out = nullptr;
        require(s);
        *out = owned_preview(s->model.symmetry_mirror_preview(mirror_options(o)));
    });
}
cpgeo_status cpgeo_surface_symmetry_rotational_preview(const cpgeo_surface *s,
                                                       const cpgeo_symmetry_rotational_options *o,
                                                       const cpgeo_symmetric_mesh **out)
{
    return guarded([&] {
        require(out);
        *out = nullptr;
        require(s);
        *out = owned_preview(s->model.symmetry_rotational_preview(rotation_options(o)));
    });
}
cpgeo_status cpgeo_surface_symmetry_mirror_apply(cpgeo_surface *s, const cpgeo_symmetry_mirror_options *o)
{
    return guarded([&] {
        require(s);
        s->model.symmetry_mirror_apply(mirror_options(o));
    });
}
cpgeo_status cpgeo_surface_symmetry_rotational_apply(cpgeo_surface *s,
                                                     const cpgeo_symmetry_rotational_options *o)
{
    return guarded([&] {
        require(s);
        s->model.symmetry_rotational_apply(rotation_options(o));
    });
}
cpgeo_status cpgeo_surface_fit_spline_patches(const cpgeo_surface *surface, const cpgeo_fit_options *options,
                                              const cpgeo_spline_fit **out)
{
    return guarded([&] {
        require(out);
        *out = nullptr;
        require(surface);
        const cpgeo_fit_options defaults = CPGEO_FIT_OPTIONS_INIT;
        const auto &o = options ? *options : defaults;
        const auto fit = surface->model.fit_spline_patches({o.tolerance, o.max_spans, o.target_nodes});
        std::unique_ptr<cpgeo_spline_fit, decltype(&cpgeo_spline_fit_destroy)> result(new cpgeo_spline_fit{},
                                                                                      cpgeo_spline_fit_destroy);
        auto patches = new cpgeo_spline_patch[fit.patches.size()]{};
        result->patches = patches;
        result->patch_count = fit.patches.size();
        result->max_error = fit.max_error;
        result->rms_error = fit.rms_error;
        result->max_seam_angle_deg = fit.max_seam_angle_deg;
        if (fit.chart)
        {
            const auto &f = *fit.chart;
            auto chart = new cpgeo_axial_chart{};
            result->chart = chart;
            std::copy_n(f.north.begin(), 3, chart->north);
            std::copy_n(f.tangent.begin(), 3, chart->tangent);
            std::copy_n(f.bitangent.begin(), 3, chart->bitangent);
            chart->inverse_pole = f.inverse_pole;
            chart->north_radius = f.north_radius;
            chart->south_radius = f.south_radius;
        }
        for (std::size_t i = 0; i < fit.patches.size(); ++i)
        {
            const auto &p = fit.patches[i];
            auto &q = patches[i];
            q.u_break_count = p.u_breaks.size();
            q.v_break_count = p.v_breaks.size();
            q.u_breaks = copy_array(p.u_breaks).release();
            q.v_breaks = copy_array(p.v_breaks).release();
            q.poles = copy_array(flatten(p.poles)).release();
            q.root_face = p.root_face;
            q.source_node_count = p.source_node_count;
            std::copy_n(p.bounds.begin(), 4, q.bounds);
        }
        *out = result.release();
    });
}
cpgeo_status cpgeo_write_step(const cpgeo_spline_fit *source, const char *path)
{
    return guarded([&] {
        require(source);
        require(path);
        require(source->patches);
        cpgeo::SplineFit fit;
        fit.patches.reserve(source->patch_count);
        const auto breaks = [](const double *values, std::size_t count) {
            require(values);
            if (count < 2 || count > 129 || values[0] != 0 || values[count - 1] != 1)
                throw std::invalid_argument("Invalid spline breaks");
            for (std::size_t i = 1; i < count; ++i)
                if (!(values[i] > values[i - 1]))
                    throw std::invalid_argument("Invalid knot sequence");
            return std::vector<double>(values, values + count);
        };
        for (size_t i = 0; i < source->patch_count; ++i)
        {
            const auto &p = source->patches[i];
            auto &patch = fit.patches.emplace_back();
            patch.u_breaks = breaks(p.u_breaks, p.u_break_count);
            patch.v_breaks = breaks(p.v_breaks, p.v_break_count);
            patch.poles = read_rows<3>(p.poles, (p.u_break_count + 2) * (p.v_break_count + 2));
            for (const auto &point : patch.poles)
                for (auto x : point)
                    if (!std::isfinite(x))
                        throw std::invalid_argument("Nonfinite spline pole");
        }
        cpgeo::write_step(fit, std::filesystem::u8path(path));
    });
}

cpgeo_status cpgeo_triangulate_reference(const double *nodes, size_t count, const cpgeo_mesh **out)
{
    return guarded([&] {
        require(out);
        *out = nullptr;
        auto points = read_rows<3>(nodes, count);
        auto faces = cpgeo::utils::triangulate_unit_sphere(points);
        *out = new cpgeo_mesh(owned_mesh({std::move(points), std::move(faces)}));
    });
}
cpgeo_status cpgeo_optimize_mesh_edges(const cpgeo_mesh *input, size_t iterations, const cpgeo_mesh **out)
{
    return guarded([&] {
        require(out);
        *out = nullptr;
        auto mesh = read_mesh(input);
        const auto topology = cpgeo::utils::optimize_edge_flips(
            mesh.vertices, cpgeo::HalfEdgeMesh(mesh.vertices.size(), std::move(mesh.triangles)), iterations);
        mesh.triangles.assign(topology.triangles().begin(), topology.triangles().end());
        *out = new cpgeo_mesh(owned_mesh(mesh));
    });
}
