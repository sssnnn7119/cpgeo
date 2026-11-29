#include "detail/surface_reconstructor.h"
#include "detail/serial_region.h"
#include "detail/spline_atlas.h"
#include <numbers>
#include "utils/triangulation.h"
#include "utils/sphere_frame.h"
#include "utils/conjugate_gradient.h"
#include "types/numerical_error.h"
#include "runtime.h"
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <map>
#include <mutex>
#include <numeric>
#include <set>
#include <thread>

namespace cpgeo::detail
{
    SurfaceReconstructor::SurfaceReconstructor(const SurfaceBuilder &builder, const SurfaceMapper &mapper)
        : builder_(builder), mapper_(mapper)
    {
    }

    // Signed tetrahedral contribution relative to the sphere centre, multiplied by six.
    static double volume6(const Point3 &a, const Point3 &b, const Point3 &c)
    {
        return a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]) +
               a[2] * (b[0] * c[1] - b[1] * c[0]);
    }

    // Visits a closed one-ring in oriented half-edge order.
    template <class Function> static void visit_ring(const HalfEdgeMesh &mesh, Index v, Function visit)
    {
        const auto first = mesh.outgoing(v);
        auto edge = first;
        do
        {
            visit(mesh.origin(mesh.next(edge)), edge / 3);
            edge = mesh.next(mesh.twin(edge));
        } while (edge != first);
    }

    TriangleMesh SurfaceReconstructor::adapt_seed_density(const SurfaceState &state, TriangleMesh mesh,
                                                          double size, std::size_t fixed) const
    {
        using Edge = std::pair<Index, Index>;
        for (int splits = 0;;)
        {
            const auto p = mapper_.evaluate_reference(state, mesh.vertices).positions;
            const auto topology =
                utils::optimize_edge_flips(p, HalfEdgeMesh(p.size(), mesh.triangles), 100, mesh.vertices, fixed);
            mesh.triangles.assign(topology.triangles().begin(), topology.triangles().end());
            if (splits == 10)
                break;
            using Candidate = std::tuple<double, Index, Index>;
            std::vector<Candidate> candidates;
            for (const auto &face : mesh.triangles)
                for (int k = 0; k < 3; ++k)
                {
                    const auto a = face[k], b = face[(k + 1) % 3];
                    if (a >= b || std::size_t(b) < fixed)
                        continue;
                    const double length = std::hypot(p[a][0] - p[b][0], p[a][1] - p[b][1], p[a][2] - p[b][2]);
                    if (length < size * .5 && std::size_t(a) >= fixed)
                        candidates.emplace_back(length, a, b);
                    else if (length > size * 1.5)
                        candidates.emplace_back(-length, a, b);
                }
            std::sort(candidates.begin(), candidates.end(), [](const Candidate &a, const Candidate &b) {
                const bool collapse_a = std::get<0>(a) >= 0, collapse_b = std::get<0>(b) >= 0;
                return collapse_a != collapse_b ? collapse_a : a < b;
            });
            std::vector<bool> locked(p.size());
            std::vector<Index> collapse(p.size(), -1);
            std::map<Edge, Index> midpoints;
            bool changed = false;
            for (const auto &[key, a, b] : candidates)
            {
                if (locked[a] || locked[b])
                    continue;
                Point3 mid{};
                for (int k = 0; k < 3; ++k)
                    mid[k] = mesh.vertices[a][k] + mesh.vertices[b][k];
                const auto norm = std::hypot(mid[0], mid[1], mid[2]);
                if (norm < 1e-12)
                    continue;
                for (auto &x : mid)
                    x /= norm;
                if (key >= 0)
                {
                    std::set<Index> neighbors;
                    bool valid = true;
                    int common = 0, degree = 0;
                    for (const auto end : {a, b})
                        visit_ring(topology, end, [&](Index v, Index f) {
                            if (end == a)
                                neighbors.insert(v);
                            else
                            {
                                common += neighbors.contains(v);
                                ++degree;
                            }
                            const auto &t = mesh.triangles[f];
                            if (std::find(t.begin(), t.end(), a) != t.end() &&
                                std::find(t.begin(), t.end(), b) != t.end())
                                return;
                            const int j = std::find(t.begin(), t.end(), end) - t.begin();
                            valid &=
                                volume6(mid, mesh.vertices[t[(j + 1) % 3]], mesh.vertices[t[(j + 2) % 3]]) > 0;
                        });
                    if (!valid || common != 2 || (neighbors.size() == 3 && degree == 3))
                        continue;
                    for (const auto end : {a, b})
                        visit_ring(topology, end, [&](Index v, Index) { locked[v] = true; });
                    collapse[b] = a;
                    mesh.vertices[a] = mid;
                }
                else
                {
                    midpoints[{a, b}] = static_cast<Index>(mesh.vertices.size());
                    mesh.vertices.push_back(mid);
                }
                locked[a] = locked[b] = true;
                changed = true;
            }
            if (!changed)
                break;
            splits += !midpoints.empty();
            std::vector<Triangle> faces;
            for (auto t : mesh.triangles)
            {
                bool split = false;
                for (int k = 0; k < 3; ++k)
                {
                    const Index a = t[k], b = t[(k + 1) % 3], c = t[(k + 2) % 3];
                    const auto it = midpoints.find(std::minmax(a, b));
                    if (it == midpoints.end())
                        continue;
                    faces.push_back({a, it->second, c});
                    faces.push_back({it->second, b, c});
                    split = true;
                    break;
                }
                if (split)
                    continue;
                for (auto &v : t)
                    if (collapse[v] >= 0)
                        v = collapse[v];
                if (t[0] != t[1] && t[1] != t[2] && t[0] != t[2])
                    faces.push_back(t);
            }
            std::vector<Index> next(mesh.vertices.size());
            Index kept = 0;
            for (std::size_t i = 0; i < mesh.vertices.size(); ++i)
                if (i >= collapse.size() || collapse[i] < 0)
                {
                    next[i] = kept;
                    mesh.vertices[kept++] = mesh.vertices[i];
                }
            mesh.vertices.resize(kept);
            for (auto &t : faces)
                for (auto &v : t)
                    v = next[v];
            mesh.triangles = std::move(faces);
        }
        return mesh;
    }

    std::vector<SmoothingPatch> SurfaceReconstructor::build_smoothing_patches(std::span<const Point3> points,
                                                                              const HalfEdgeMesh &mesh,
                                                                              std::size_t fixed)
    {
        std::array<std::vector<Index>, 6> roots;
        for (std::size_t i = fixed; i < points.size(); ++i)
        {
            const auto &p = points[i];
            const int axis = std::max_element(p.begin(), p.end(),
                                              [](double a, double b) { return std::abs(a) < std::abs(b); }) -
                             p.begin();
            roots[2 * axis + (p[axis] < 0)].push_back(static_cast<Index>(i));
        }
        std::vector<SmoothingPatch> patches;
        std::vector<Index> index(points.size(), -1), uses(mesh.triangles().size());
        for (int face = 0; face < 6; ++face)
        {
            const auto split = [&](auto &&self, std::span<Index> core, int dir) -> void {
                if (core.empty())
                    return;
                if (core.size() > 64)
                {
                    const auto half = core.size() / 2;
                    const auto coordinate = [&](Index v) {
                        return points[v][(face / 2 + 1 + dir) % 3] / std::abs(points[v][face / 2]);
                    };
                    std::nth_element(core.begin(), core.begin() + half, core.end(), [&](Index a, Index b) {
                        return std::pair{coordinate(a), a} < std::pair{coordinate(b), b};
                    });
                    self(self, core.first(half), 1 - dir);
                    self(self, core.subspan(half), 1 - dir);
                    return;
                }
                auto &patch = patches.emplace_back();
                const auto add = [&](Index v) {
                    if (index[v] < 0)
                    {
                        index[v] = static_cast<Index>(patch.ids.size());
                        patch.ids.push_back(v);
                    }
                };
                for (auto v : core)
                    add(v);
                std::size_t start = 0;
                for (int ring = 0; ring < 2; ++ring)
                {
                    const auto end = patch.ids.size();
                    for (auto j = start; j < end; ++j)
                        visit_ring(mesh, patch.ids[j], [&](Index v, Index) {
                            if (std::size_t(v) >= fixed)
                                add(v);
                        });
                    start = end;
                }
                patch.active_count = patch.ids.size();
                for (Index j = 0; std::size_t(j) < patch.active_count; ++j)
                    visit_ring(mesh, patch.ids[j], [&](Index v, Index) {
                        add(v);
                        if (index[v] > j)
                            patch.edges.push_back({j, index[v]});
                    });
                for (Index j = 0; std::size_t(j) < patch.active_count; ++j)
                    visit_ring(mesh, patch.ids[j], [&](Index, Index f) {
                        auto tri = mesh.triangles()[f];
                        for (auto &v : tri)
                            v = index[v];
                        if (*std::min_element(tri.begin(), tri.end()) == j)
                        {
                            patch.faces.push_back(tri);
                            patch.source_faces.push_back(f);
                            ++uses[f];
                        }
                    });
                for (auto v : patch.ids)
                    index[v] = -1;
            };
            split(split, roots[face], 0);
        }
        for (auto &patch : patches)
            for (auto f : patch.source_faces)
            {
                const auto &t = mesh.triangles()[f];
                patch.volume_budget6 +=
                    .05 * std::abs(volume6(points[t[0]], points[t[1]], points[t[2]])) / uses[f];
            }
        return patches;
    }

    std::vector<Point3> SurfaceReconstructor::smooth_patch(const SurfaceState &state,
                                                           const SmoothingPatch &patch,
                                                           std::vector<Point3> local) const
    {
        const auto n = patch.active_count;
        const auto frame = utils::choose_patch_frame(std::span(local).first(n));
        const auto volume = [&](const auto &points) {
            double sum = 0;
            for (const auto &t : patch.faces)
            {
                const auto v = volume6(points[t[0]], points[t[1]], points[t[2]]);
                if (!(v > 0))
                    return -1.;
                sum += v;
            }
            return sum;
        };
        const double initial = volume(local), budget = std::min(.05 * initial, patch.volume_budget6);
        const auto energy = [&](const auto &p) {
            double sum = 0;
            for (auto [i, j] : patch.edges)
            {
                double squared = 0;
                for (int k = 0; k < 3; ++k)
                    squared += std::pow(p[i][k] - p[j][k], 2);
                sum += squared * squared;
            }
            return sum;
        };
        auto positions = mapper_.evaluate_reference(state, local).positions;
        double loss = energy(positions);
        for (int iteration = 0; iteration < 500; ++iteration)
        {
            const auto eval =
                mapper_.evaluate_in_chart(state, std::span(local).first(n), frame, EvaluationOrder::second);
            std::vector<std::map<Index, double>> hessian(2 * n);
            std::vector<double> rhs(2 * n), scale(2 * n, 1);
            for (auto [a, b] : patch.edges)
            {
                Point3 diff{};
                for (int k = 0; k < 3; ++k)
                    diff[k] = positions[a][k] - positions[b][k];
                const auto squared = std::inner_product(diff.begin(), diff.end(), diff.begin(), 0.);
                for (auto i : {a, b})
                    if (std::size_t(i) < n)
                        for (int u = 0; u < 2; ++u)
                        {
                            const int row = 2 * i + u;
                            for (int k = 0; k < 3; ++k)
                            {
                                const double g = (i == a ? 4 : -4) * squared * diff[k];
                                rhs[row] -= g * eval.first[i][k][u];
                                for (int v = 0; v < 2; ++v)
                                    hessian[row][2 * i + v] += g * eval.second[i][k][u][v];
                            }
                            for (auto j : {a, b})
                                if (std::size_t(j) < n)
                                    for (int v = 0; v < 2; ++v)
                                    {
                                        double left = 0, right = 0, product = 0;
                                        for (int k = 0; k < 3; ++k)
                                        {
                                            left += diff[k] * eval.first[i][k][u];
                                            right += diff[k] * eval.first[j][k][v];
                                            product += eval.first[i][k][u] * eval.first[j][k][v];
                                        }
                                        hessian[row][2 * j + v] +=
                                            (i == j ? 1 : -1) * (8 * left * right + 4 * squared * product);
                                    }
                        }
            }
            std::vector<std::size_t> offsets{0};
            std::vector<Index> columns;
            std::vector<double> values;
            for (std::size_t i = 0; i < 2 * n; ++i)
                if (std::abs(hessian[i][i]) > 0)
                    scale[i] = 1 / std::sqrt(std::abs(hessian[i][i]));
            for (std::size_t i = 0; i < 2 * n; ++i)
            {
                for (auto [j, value] : hessian[i])
                {
                    if (std::abs(value) < 1e-8)
                        continue;
                    columns.push_back(j);
                    values.push_back(value * scale[i] * scale[j]);
                }
                offsets.push_back(values.size());
                rhs[i] *= scale[i];
            }
            auto step =
                utils::conjugate_gradient({offsets, columns, values}, rhs, {10000, 1e-6, 1e-20}).solution;
            // Choose the descent sign of the scaled Newton direction.
            if (std::inner_product(step.begin(), step.end(), rhs.begin(), 0.) < 0)
                for (auto &x : step)
                    x = -x;
            for (std::size_t i = 0; i < step.size(); ++i)
                step[i] *= scale[i];
            if (std::inner_product(step.begin(), step.end(), step.begin(), 0.) < .01)
                break;
            std::vector<Point2> uv;
            for (const auto &p : std::span(local).first(n))
                uv.push_back(utils::project_to_chart(p, frame));
            bool accepted = false;
            auto trial = local;
            for (int back = 0; back < 30; ++back)
            {
                const double alpha = std::ldexp(1., -back);
                for (std::size_t i = 0; i < n; ++i)
                    trial[i] = utils::lift_from_chart(
                        {uv[i][0] + alpha * step[2 * i], uv[i][1] + alpha * step[2 * i + 1]}, frame);
                const auto trial_volume = volume(trial);
                if (trial_volume <= 0 || std::abs(trial_volume - initial) >= budget)
                    continue;
                const auto moved = mapper_.evaluate_reference(state, std::span(trial).first(n)).positions;
                std::copy(moved.begin(), moved.end(), positions.begin());
                const double next = energy(positions);
                if (next < loss)
                {
                    local.swap(trial);
                    loss = next;
                    accepted = true;
                    break;
                }
            }
            if (!accepted)
                break;
        }
        local.resize(n);
        return local;
    }

    std::vector<Point3> SurfaceReconstructor::run_patch_sweep(const SurfaceState &state,
                                                              std::span<const SmoothingPatch> patches,
                                                              std::vector<Point3> vertices) const
    {
        if (patches.empty())
            return vertices;
        std::vector<std::vector<Index>> readers(vertices.size()), successors(patches.size());
        std::vector<Index> writer(vertices.size(), -1), pending(patches.size());
        std::deque<Index> ready;
        for (Index i = 0; std::size_t(i) < patches.size(); ++i)
        {
            std::set<Index> dependencies;
            const auto &patch = patches[i];
            for (std::size_t j = 0; j < patch.ids.size(); ++j)
            {
                const auto v = patch.ids[j];
                if (writer[v] >= 0)
                    dependencies.insert(writer[v]);
                if (j < patch.active_count)
                {
                    dependencies.insert(readers[v].begin(), readers[v].end());
                    readers[v].clear();
                    writer[v] = i;
                }
                else
                    readers[v].push_back(i);
            }
            for (auto d : dependencies)
                successors[d].push_back(i);
            pending[i] = static_cast<Index>(dependencies.size());
            if (!pending[i])
                ready.push_back(i);
        }
        std::mutex mutex;
        std::condition_variable available;
        std::size_t remaining = patches.size();
        std::exception_ptr failure;
        const auto worker = [&] {
            const SerialRegion serial;
            try
            {
                while (true)
                {
                    std::unique_lock lock(mutex);
                    available.wait(lock, [&] { return failure || !remaining || !ready.empty(); });
                    if (failure || !remaining)
                        return;
                    const auto i = ready.front();
                    ready.pop_front();
                    const auto &patch = patches[i];
                    std::vector<Point3> local;
                    for (auto v : patch.ids)
                        local.push_back(vertices[v]);
                    lock.unlock();
                    auto moved = smooth_patch(state, patch, std::move(local));
                    lock.lock();
                    for (std::size_t j = 0; j < moved.size(); ++j)
                        vertices[patch.ids[j]] = moved[j];
                    for (auto s : successors[i])
                        if (!--pending[s])
                            ready.push_back(s);
                    --remaining;
                    available.notify_all();
                }
            }
            catch (...)
            {
                std::lock_guard lock(mutex);
                failure = std::current_exception();
                available.notify_all();
            }
        };
        std::vector<std::thread> workers;
        const auto count = std::min(thread_budget(), patches.size());
        try
        {
            for (std::size_t i = 1; i < count; ++i)
                workers.emplace_back(worker);
        }
        catch (...)
        {
            {
                const std::lock_guard lock(mutex);
                failure = std::current_exception();
            }
            available.notify_all();
        }
        worker();
        for (auto &thread : workers)
            thread.join();
        if (failure)
            std::rethrow_exception(failure);
        return vertices;
    }

    TriangleMesh SurfaceReconstructor::sample_reference_mesh(const SurfaceState &state,
                                                             const SamplingOptions &options,
                                                             std::span<const Point3> seeds,
                                                             std::size_t fixed) const
    {
        if (seeds.empty())
            seeds = state.geometry.reference_nodes;
        if (!(options.seed_size > 0) || !std::isfinite(options.seed_size) || fixed > seeds.size())
            throw std::invalid_argument("Invalid sampling options or fixed prefix");
        return refine_reference_mesh(state, options,
                                     {{seeds.begin(), seeds.end()}, utils::triangulate_unit_sphere(seeds)}, fixed);
    }

    TriangleMesh SurfaceReconstructor::refine_reference_mesh(const SurfaceState &state,
                                                             const SamplingOptions &options,
                                                             TriangleMesh mesh, std::size_t fixed) const
    {
        mesh = adapt_seed_density(state, std::move(mesh), options.seed_size, fixed);
        for (std::size_t i = 0; i < options.smoothing_sweeps; ++i)
        {
            HalfEdgeMesh topology(mesh.vertices.size(), mesh.triangles);
            const auto patches = build_smoothing_patches(mesh.vertices, topology, fixed);
            mesh.vertices = run_patch_sweep(state, patches, std::move(mesh.vertices));
            const auto positions = mapper_.evaluate_reference(state, mesh.vertices).positions;
            topology = utils::optimize_edge_flips(positions, std::move(topology), 10000, mesh.vertices, fixed);
            mesh.triangles.assign(topology.triangles().begin(), topology.triangles().end());
        }
        return mesh;
    }

    TriangleMesh SurfaceReconstructor::sample_mesh(const SurfaceState &state, const SamplingOptions &options,
                                                   std::span<const Point3> seeds, std::size_t fixed) const
    {
        auto mesh = sample_reference_mesh(state, options, seeds, fixed);
        mesh.vertices = mapper_.evaluate_reference(state, mesh.vertices).positions;
        return mesh;
    }

    std::vector<Point3> SurfaceReconstructor::fit_control_points(const SurfaceState &state,
                                                                 std::span<const Point3> targets,
                                                                 std::span<const Point3> fixed,
                                                                 double alpha) const
    {
        const auto basis = mapper_.basis_reference(state, state.geometry.reference_nodes);
        const auto n = targets.size();
        std::vector<Point3> controls(targets.begin(), targets.end());
        std::copy(fixed.begin(), fixed.end(), controls.begin());
        for (int axis = 0; axis < 3; ++axis)
        {
            std::vector<double> delta(n), residual(n), gradient(n), direction(n), product(n);
            for (std::size_t i = 0; i < n; ++i)
            {
                residual[i] = targets[i][axis];
                for (auto k = basis.query_point_offsets[i]; k < basis.query_point_offsets[i + 1]; ++k)
                    residual[i] -= basis.value[k] * controls[basis.control_indices[k]][axis];
            }
            const auto update = [&] {
                for (std::size_t i = 0; i < n; ++i)
                    gradient[i] = -alpha * delta[i];
                for (std::size_t i = 0; i < n; ++i)
                    for (auto k = basis.query_point_offsets[i]; k < basis.query_point_offsets[i + 1]; ++k)
                        gradient[basis.control_indices[k]] += basis.value[k] * residual[i];
                std::fill_n(gradient.begin(), fixed.size(), 0.);
                return std::inner_product(gradient.begin(), gradient.end(), gradient.begin(), 0.);
            };
            double norm = update();
            if (!std::isfinite(norm))
                throw NumericalError("Nonfinite control fitting gradient");
            const double target = norm * 1e-20;
            direction = gradient;
            for (std::size_t step = 0; norm > target; ++step)
            {
                if (step >= std::min(std::size_t(10000), 8 * n))
                    throw NumericalError("Control fitting failed to converge");
                double curvature = 0;
                for (std::size_t i = 0; i < n; ++i)
                {
                    double value = 0;
                    for (auto k = basis.query_point_offsets[i]; k < basis.query_point_offsets[i + 1]; ++k)
                        value += basis.value[k] * direction[basis.control_indices[k]];
                    product[i] = value;
                    curvature += value * value + alpha * direction[i] * direction[i];
                }
                if (!(curvature > 0) || !std::isfinite(curvature))
                    throw NumericalError("Singular control fitting system");
                const double length = norm / curvature;
                for (std::size_t i = 0; i < n; ++i)
                {
                    delta[i] += length * direction[i];
                    residual[i] -= length * product[i];
                }
                const double next = update();
                if (!std::isfinite(next))
                    throw NumericalError("Nonfinite control fitting step");
                for (std::size_t i = 0; i < n; ++i)
                    direction[i] = gradient[i] + (next / norm) * direction[i];
                norm = next;
            }
            for (std::size_t i = fixed.size(); i < n; ++i)
                controls[i][axis] += delta[i];
        }
        return controls;
    }

    Reconstruction SurfaceReconstructor::reconstruct(const SurfaceState &state,
                                                     const ReconstructionOptions &options,
                                                     std::span<const Index> fixed_indices) const
    {
        if (options.fit_controls && (!(options.matching_alpha >= 0) || !std::isfinite(options.matching_alpha)))
            throw std::invalid_argument("Invalid matching regularization");
        std::vector<bool> fixed(state.geometry.reference_nodes.size());
        std::vector<Index> order(fixed.size());
        std::vector<Point3> seeds, anchors;
        for (Index v : fixed_indices)
        {
            if (v < 0 || std::size_t(v) >= fixed.size() || fixed[v])
                throw std::invalid_argument("Invalid fixed index");
            fixed[v] = true;
            order[v] = static_cast<Index>(seeds.size());
            seeds.push_back(state.geometry.reference_nodes[v]);
            anchors.push_back(state.geometry.control_mesh.vertices[v]);
        }
        for (std::size_t i = 0; i < fixed.size(); ++i)
            if (!fixed[i])
            {
                order[i] = static_cast<Index>(seeds.size());
                seeds.push_back(state.geometry.reference_nodes[i]);
            }
        TriangleMesh mesh;
        if (anchors.empty())
            mesh = sample_mesh(state, options.sampling, seeds, 0);
        else
        {
            if (!(options.sampling.seed_size > 0) || !std::isfinite(options.sampling.seed_size))
                throw std::invalid_argument("Invalid sampling options");
            // A spherical Delaunay diagonal may cut across a pinned planar triangle.
            // Preserve its connectivity as well as its three physical control positions.
            auto faces = state.geometry.control_mesh.triangles;
            for (auto &face : faces)
                for (auto &index : face)
                    index = order[index];
            mesh = refine_reference_mesh(state, options.sampling, {std::move(seeds), std::move(faces)}, anchors.size());
            mesh.vertices = mapper_.evaluate_reference(state, mesh.vertices).positions;
        }
        const auto targets = mesh.vertices;
        std::copy(anchors.begin(), anchors.end(), mesh.vertices.begin());
        auto candidate = builder_.build(std::move(mesh), state.geometry.options);
        if (options.fit_controls)
            candidate.geometry.control_mesh.vertices =
                fit_control_points(candidate, targets, anchors, options.matching_alpha);
        std::vector<Index> indices(anchors.size());
        std::iota(indices.begin(), indices.end(), 0);
        return {std::move(candidate), std::move(indices)};
    }
} // namespace cpgeo::detail

namespace cpgeo::detail
{
    /// Splits all intersecting rectangles along a common cube coordinate.
    /// @param[in] tiles Current conforming partition.
    /// @param[in] axis Cube coordinate axis.
    /// @param[in] cut Root-coordinate position in [0,1].
    /// @return Updated partition with each node assigned to one child.
    static std::vector<SplineTile> split_strip(std::vector<SplineTile> tiles, int axis, double cut)
    {
        const auto count = tiles.size();
        for (std::size_t j = 0; j < count; ++j)
        {
            const auto axes = face_axes(tiles[j].face);
            if (axes[0] != axis && axes[1] != axis)
                continue;
            const int d = axes[1] == axis;
            const auto range = tiles[j].bounds;
            if (cut <= range[2 * d] || cut >= range[2 * d + 1])
                continue;
            SplineTile upper{tiles[j].face, range, {}};
            upper.bounds[2 * d] = cut;
            tiles[j].bounds[2 * d + 1] = cut;
            std::erase_if(tiles[j].nodes, [&](const Point2 p) {
                if (p[d] < cut)
                    return false;
                upper.nodes.push_back(p);
                return true;
            });
            tiles.push_back(std::move(upper));
        }
        return tiles;
    }

    std::vector<SplineTile> SurfaceReconstructor::partition_spline_tiles(const SurfaceState &state,
                                                                         const std::optional<AxialChart> &chart,
                                                                         const FitOptions &options) const
    {
        std::vector<SplineTile> tiles;
        for (Index face = 0; face < 6; ++face)
            tiles.push_back({face, {0, 1, 0, 1}, {}});
        for (const auto &p : state.geometry.reference_nodes)
        {
            const auto cube = to_cube(p, chart);
            const int axis = std::max_element(cube.begin(), cube.end(),
                                              [](double a, double b) { return std::abs(a) < std::abs(b); }) -
                             cube.begin();
            const int face = 2 * axis + (cube[axis] < 0);
            const auto [u, v] = face_axes(face);
            tiles[face].nodes.push_back({(cube[u] + 1) / 2, (cube[v] + 1) / 2});
        }
        // Carry each cut across its parallel strips so all neighbouring patches have matching edges.
        for (;;)
        {
            const auto crowded = std::max_element(tiles.begin(), tiles.end(), [](const auto &a, const auto &b) {
                return a.nodes.size() < b.nodes.size();
            });
            if (crowded->nodes.size() <= options.target_nodes)
                break;
            const auto &tile = *crowded;
            const auto &bounds = tile.bounds;
            int direction = (bounds[3] - bounds[2] > bounds[1] - bounds[0]);
            std::vector<double> values;
            for (int attempt = 0; attempt < 2; ++attempt)
            {
                values.clear();
                for (const auto p : tile.nodes)
                    values.push_back(p[direction]);
                std::sort(values.begin(), values.end());
                if (values.back() - values.front() > 1e-13)
                    break;
                direction = 1 - direction;
            }
            if (values.back() == values.front())
                break;
            const auto mid = values.size() / 2;
            double cut = (values[mid - 1] + values[mid]) / 2;
            if (cut <= values.front() || cut >= values.back())
                cut = std::midpoint(values.front(), values.back());
            // Prefer a common dyadic cut when it balances this strip. This
            // avoids propagating almost identical median cuts across the atlas.
            const double middle = std::midpoint(bounds[2 * direction], bounds[2 * direction + 1]);
            const auto lower = std::lower_bound(values.begin(), values.end(), middle) - values.begin();
            if (lower > 0 && std::size_t(lower) < values.size() &&
                std::min(std::size_t(lower), values.size() - lower) * 4 >= values.size())
                cut = middle;
            if (!(cut > values.front() && cut <= values.back()))
                break;
            const int axis = face_axes(tile.face)[direction];
            tiles = split_strip(std::move(tiles), axis, cut);
        }
        return tiles;
    }

    SplineFit SurfaceReconstructor::fit_spline_tiles(const SurfaceState &state, std::vector<SplineTile> tiles,
                                                     const std::optional<AxialChart> &chart,
                                                     const FitOptions &options) const
    {
        using Strip = std::tuple<int, double, double>;
        const auto strip = [](const SplineTile &tile, int d) -> Strip {
            return {face_axes(tile.face)[d], tile.bounds[2 * d], tile.bounds[2 * d + 1]};
        };
        std::map<Strip, std::vector<double>> breaks;
        for (const auto &tile : tiles)
            for (int d = 0; d < 2; ++d)
                breaks[strip(tile, d)] = {0, 1};
        int normal_passes = 0;
        std::map<Strip, int> refinement_depth;
        for (;;)
        {
            SplineFit fit;
            fit.chart = chart;
            std::size_t samples = 0;
            double squared_sum = 0;
            std::optional<Strip> unresolved;
            std::map<Strip, std::set<double>> proposed, normal_refinements;
            std::map<Point3, Point3> seam_normals, seam_poles;
            for (const auto &tile : tiles)
            {
                SplinePatch patch;
                patch.root_face = tile.face;
                patch.bounds = tile.bounds;
                patch.source_node_count = tile.nodes.size();
                patch.u_breaks = breaks.at(strip(tile, 0));
                patch.v_breaks = breaks.at(strip(tile, 1));
                const auto cube = [&](double u, double v) {
                    return cube_site(tile.face, std::lerp(tile.bounds[0], tile.bounds[1], u),
                                     std::lerp(tile.bounds[2], tile.bounds[3], v));
                };
                const auto us = spline_sites(patch.u_breaks), vs = spline_sites(patch.v_breaks);
                std::vector<Point3> input;
                for (double u : us)
                    for (double v : vs)
                        input.push_back(from_cube(cube(u, v), chart));
                patch.poles = interpolate_grid(patch.u_breaks, patch.v_breaks,
                                               mapper_.evaluate_reference(state, input).positions);
                // Both sides of a strip use the same knot vector. Identify
                // boundary control variables by their Greville sites on the cube.
                for (std::size_t i = 0; i < us.size(); ++i)
                    for (std::size_t j = 0; j < vs.size(); ++j)
                    {
                        if (i && j && i + 1 < us.size() && j + 1 < vs.size())
                            continue;
                        auto &pole = patch.poles[i * vs.size() + j];
                        pole = seam_poles.try_emplace(cube(us[i], vs[j]), pole).first->second;
                    }
                const auto probes = [](const auto &axis) {
                    std::vector<double> result;
                    for (std::size_t j = 1; j < axis.size(); ++j)
                        for (int k = 0; k < 4; ++k)
                            result.push_back(std::lerp(axis[j - 1], axis[j], k * .25));
                    result.push_back(1);
                    return result;
                };
                std::vector<Point2> check;
                const auto pu = probes(patch.u_breaks), pv = probes(patch.v_breaks);
                for (double u : pu)
                    for (double v : pv)
                        check.push_back({u, v});
                for (const auto &p : tile.nodes)
                    check.push_back(
                        {std::clamp((p[0] - tile.bounds[0]) / (tile.bounds[1] - tile.bounds[0]), 0., 1.),
                         std::clamp((p[1] - tile.bounds[2]) / (tile.bounds[3] - tile.bounds[2]), 0., 1.)});
                input.clear();
                for (const auto &[u, v] : check)
                    input.push_back(from_cube(cube(u, v), chart));
                const auto targets = mapper_.evaluate_reference(state, input).positions;
                for (std::size_t j = 0; j < check.size(); ++j)
                {
                    const auto [u, v] = check[j];
                    const auto [p, du, dv] = evaluate_patch(patch, u, v);
                    const auto &q = targets[j];
                    const double error = std::hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
                    if (!std::isfinite(error))
                        throw NumericalError("Nonfinite patch fit");
                    squared_sum += error * error;
                    if (error > fit.max_error && error > options.tolerance)
                    {
                        const auto u_strip = strip(tile, 0), v_strip = strip(tile, 1);
                        const double uspan = (tile.bounds[1] - tile.bounds[0]) / (patch.u_breaks.size() - 1);
                        const double vspan = (tile.bounds[3] - tile.bounds[2]) / (patch.v_breaks.size() - 1);
                        unresolved = uspan >= vspan ? u_strip : v_strip;
                        if (refinement_depth[*unresolved] >= 6)
                            unresolved = (*unresolved == u_strip ? v_strip : u_strip);
                    }
                    fit.max_error = std::max(fit.max_error, error);
                    ++samples;
                    double angle = 0;
                    if (u == 0 || v == 0 || u == 1 || v == 1)
                    {
                        Point3 normal{};
                        for (int k = 0; k < 3; ++k)
                            normal[k] = du[(k + 1) % 3] * dv[(k + 2) % 3] - du[(k + 2) % 3] * dv[(k + 1) % 3];
                        const double length = std::hypot(normal[0], normal[1], normal[2]);
                        if (length > 0)
                        {
                            for (auto &x : normal)
                                x /= length;
                            const auto [it, new_site] = seam_normals.try_emplace(cube(u, v), normal);
                            if (!new_site)
                                angle = std::acos(std::clamp(std::inner_product(normal.begin(), normal.end(),
                                                                                it->second.begin(), 0.),
                                                             -1., 1.)) *
                                        180 / std::numbers::pi;
                            fit.max_seam_angle_deg = std::max(fit.max_seam_angle_deg, angle);
                        }
                    }
                    if (error > options.tolerance || (normal_passes < 2 && angle > .24))
                        for (int d = 0; d < 2; ++d)
                        {
                            const auto key = strip(tile, d);
                            const auto &t = breaks.at(key);
                            const auto it = std::clamp(std::upper_bound(t.begin(), t.end(), check[j][d]),
                                                       t.begin() + 1, t.end() - 1);
                            auto &hints = error > options.tolerance ? proposed : normal_refinements;
                            hints[key].insert(std::midpoint(*(it - 1), *it));
                        }
                }
                fit.patches.push_back(std::move(patch));
            }
            fit.rms_error = std::sqrt(squared_sum / samples);
            if (fit.max_error <= options.tolerance)
            {
                proposed = std::move(normal_refinements);
                if (proposed.empty() || normal_passes++ >= 2)
                    return fit;
            }
            bool refined = false;
            for (auto &[key, new_points] : proposed)
            {
                auto &t = breaks.at(key);
                for (auto x : new_points)
                {
                    if (t.size() - 1 >= options.max_spans)
                        break;
                    t.push_back(x);
                    refined = true;
                }
                std::sort(t.begin(), t.end());
            }
            if (!refined)
            {
                if (fit.max_error <= options.tolerance)
                    return fit;
                if (!unresolved || options.max_spans < 4 || refinement_depth[*unresolved] >= 6)
                    throw NumericalError("B-spline fit exceeds sampled position tolerance at span limit");
                const auto [axis, lo, hi] = *unresolved;
                const auto cut = std::midpoint(lo, hi);
                if (!(cut > lo && cut < hi))
                    throw NumericalError("Spline tile reached coordinate precision");
                tiles = split_strip(std::move(tiles), axis, cut);
                for (int half = 0; half < 2; ++half)
                {
                    const Strip child{axis, half ? cut : lo, half ? hi : cut};
                    auto &t = breaks[child];
                    t = {0};
                    for (double x : breaks.at(*unresolved))
                    {
                        const double local = 2 * x - half;
                        if (local > 0 && local < 1)
                            t.push_back(local);
                    }
                    t.push_back(1);
                    refinement_depth[child] = refinement_depth[*unresolved] + 1;
                }
            }
        }
    }

    SplineFit SurfaceReconstructor::fit_spline_patches(const SurfaceState &state,
                                                       const FitOptions &options) const
    {
        if (!(options.tolerance > 0) || !std::isfinite(options.tolerance) || options.max_spans < 1 ||
            options.max_spans > 128 || !options.target_nodes)
            throw std::invalid_argument("Invalid patch fit options");
        const auto chart = select_axial_chart(state.geometry);
        return fit_spline_tiles(state, partition_spline_tiles(state, chart, options), chart, options);
    }
} // namespace cpgeo::detail
