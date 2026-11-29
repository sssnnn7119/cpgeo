#include "detail/surface_builder.h"
#include "utils/conjugate_gradient.h"
#include "utils/parallel_rows.h"
#include "utils/sphere_frame.h"
#include "types/numerical_error.h"
#include <algorithm>
#include <cmath>
#include <numbers>
#include <future>
#include <numeric>
#include <queue>
#include <unordered_map>

namespace cpgeo::detail
{
    namespace
    {
        /// Visits all neighbors in a closed vertex fan in half-edge order.
        /// @param[in] topology Closed manifold mesh.
        /// @param[in] vertex Fan center.
        /// @param[in] visit Callback receiving the neighboring control index.
        template <class Visitor>
        void for_neighbors(const HalfEdgeMesh &topology, const Index vertex, const Visitor &visit)
        {
            const auto start = topology.outgoing(vertex);
            auto edge = start;
            do
            {
                visit(topology.origin(topology.next(edge)));
                edge = topology.next(topology.twin(edge));
            } while (edge != start);
        }

        /// Returns graph distances from a seed, with -1 for unreachable vertices.
        /// @param[in] topology Closed mesh with used vertices.
        /// @param[in] seed Source vertex.
        /// @return One hop count per mesh vertex.
        std::vector<Index> graph_distances(const HalfEdgeMesh &topology, const Index seed)
        {
            std::vector<Index> distances(topology.vertex_count(), -1), queue{seed};
            distances[seed] = 0;
            for (std::size_t i = 0; i < queue.size(); ++i)
            {
                const Index v = queue[i];
                for_neighbors(topology, v, [&](const Index w)
                              {
                    if (distances[w] < 0) {
                        distances[w] = distances[v] + 1;
                        queue.push_back(w);
                    } });
            }
            return distances;
        }

        /// Selects the original circle origin and direction for a half-edge boundary.
        /// @param[in] disk Oriented disk with faces in original control-mesh order.
        /// @param[in] loop Ordered half-edge boundary.
        /// @return The same loop phased to the legacy chart on this standard-library implementation.
        std::vector<Index> chart_boundary(const HalfEdgeMesh &disk, std::vector<Index> loop)
        {
            // The phase changes the subsequent overlapping-chart solves. Match the
            // legacy edge-key visitation solely to select its two chart anchors.
            std::unordered_map<std::uint64_t, Index> edges;
            for (Index e = 0; std::size_t(e) < 3 * disk.triangles().size(); ++e)
            {
                const Index a = disk.origin(e), b = disk.origin(disk.next(e));
                const auto key = (std::uint64_t(std::min(a, b)) << 32) | std::uint32_t(std::max(a, b));
                edges.emplace(key, e);
            }
            std::unordered_map<Index, Index> first_neighbor;
            for (const auto &[key, edge] : edges)
            {
                if (disk.twin(edge) != HalfEdgeMesh::invalid)
                    continue;
                const auto a = Index(key >> 32), b = Index(std::uint32_t(key));
                first_neighbor.emplace(a, b);
                first_neighbor.emplace(b, a);
            }
            const auto [start, next] = *first_neighbor.begin();
            std::rotate(loop.begin(), std::find(loop.begin(), loop.end(), start), loop.end());
            if (loop[1] != next)
                std::reverse(loop.begin() + 1, loop.end());
            return loop;
        }

        /// Returns evenly spaced circle coordinates for the ordered boundary.
        /// @param[in] i Boundary position.
        /// @param[in] count Boundary size.
        /// @param[in] radius Circle radius in chart coordinates.
        /// @return Boundary vertex in the chart plane.
        Point2 circle_point(const std::size_t i, const std::size_t count, const double radius)
        {
            const double angle = 2 * std::numbers::pi * (double(i) / count);
            return {radius * std::cos(angle), radius * std::sin(angle)};
        }

        /// Reflects a solved chart to the stereographic winding used by the legacy charts.
        /// @param[in] uv Owned chart coordinates.
        /// @param[in] t First oriented face of the original mesh.
        /// @return The oriented chart coordinates.
        std::vector<Point2> orient_chart(std::vector<Point2> uv, const Triangle &t)
        {
            const auto &a = uv[t[0]], &b = uv[t[1]], &c = uv[t[2]];
            if ((b[0] - a[0]) * (c[1] - a[1]) > (b[1] - a[1]) * (c[0] - a[0]))
                for (auto &p : uv)
                    p[0] = -p[0];
            return uv;
        }

        /// Changes chart by lifting, reflecting the pole and optionally cycling axes.
        /// @param[in] uv Current chart position.
        /// @param[in] reflect Selects the opposite pole.
        /// @param[in] cycle Rotates the axes in cyclic order.
        /// @return Coordinates in the next chart.
        Point2 change_chart(const Point2 &uv, const bool reflect, const bool cycle)
        {
            auto p = utils::lift_from_chart(uv, {});
            if (reflect)
                p[2] = -p[2];
            if (cycle)
                p = {p[1], p[2], p[0]};
            return p == Point3{0, 0, 1} ? Point2{} : utils::project_to_chart(p, {});
        }
    } // namespace

    void SurfaceBuilder::validate_control_mesh(const HalfEdgeMesh &topology)
    {
        const auto n = topology.vertex_count();
        if (n < 4 || topology.triangles().size() != 2 * (n - 2) || !topology.boundary_loops().empty())
            throw std::invalid_argument("Expected a closed genus-zero mesh");
        for (std::size_t i = 0; i < n; ++i)
            if (topology.outgoing(i) == HalfEdgeMesh::invalid)
                throw std::invalid_argument("Unused control vertex");
        const auto distances = graph_distances(topology, 0);
        if (std::find(distances.begin(), distances.end(), -1) != distances.end())
            throw std::invalid_argument("Disconnected control mesh");
    }

    std::optional<DiskCut> SurfaceBuilder::split_into_disks(const HalfEdgeMesh &topology)
    {
        const auto n = topology.vertex_count();
        const auto distances = graph_distances(topology, n > 50 ? 50 : 0);
        auto sorted = distances;
        const auto middle = sorted.begin() + n / 2 + (n % 4 == 3);
        std::nth_element(sorted.begin(), middle, sorted.end());
        for (Index t = *middle; t >= 2; t = Index(t / 1.5))
        {
            DiskCut cut;
            for (const auto d : distances)
                cut.inside.push_back(d < t);
            std::vector<Triangle> patch;
            for (const auto &face : topology.triangles())
                if (cut.inside[face[0]] && cut.inside[face[1]] && cut.inside[face[2]])
                    patch.push_back(face);
            try
            {
                const HalfEdgeMesh disk(n, std::move(patch));
                auto loops = disk.boundary_loops();
                if (loops.size() != 1)
                    continue;
                cut.boundary = chart_boundary(disk, std::move(loops.front()));
            }
            catch (const std::invalid_argument &)
            {
                continue; // This distance level can pinch a disk at a vertex.
            }
            if (2 * std::count(cut.inside.begin(), cut.inside.end(), 1) < static_cast<std::ptrdiff_t>(n))
                for (auto &inside : cut.inside)
                    inside = !inside;
            return cut;
        }
        return {};
    }

    std::vector<Point2> SurfaceBuilder::solve_harmonic_chart(const HalfEdgeMesh &topology,
                                                             const std::span<const std::uint8_t> free_vertices,
                                                             std::vector<Point2> uv)
    {
        std::vector<Index> row_index(uv.size(), -1), vertices, columns;
        for (std::size_t i = 0; i < uv.size(); ++i)
            if (free_vertices[i])
            {
                row_index[i] = static_cast<Index>(vertices.size());
                vertices.push_back(static_cast<Index>(i));
            }
        std::vector<std::size_t> offsets{0};
        std::vector<double> values;
        std::array<std::vector<double>, 2> rhs;
        for (const Index i : vertices)
        {
            const auto diagonal = values.size();
            columns.push_back(row_index[i]);
            values.push_back(0);
            Point2 boundary{};
            for_neighbors(topology, i, [&](const Index j)
                          {
                ++values[diagonal];
                if (free_vertices[j]) {
                    columns.push_back(row_index[j]);
                    values.push_back(-1);
                }
                else {
                    for (int d = 0; d < 2; ++d)
                        boundary[d] += uv[j][d];
                } });
            offsets.push_back(values.size());
            for (int d = 0; d < 2; ++d)
                rhs[d].push_back(boundary[d]);
        }
        const auto solve = [&](const int axis)
        {
            const auto &b = rhs[axis];
            const double norm = std::sqrt(std::inner_product(b.begin(), b.end(), b.begin(), 0.));
            const CgOptions options{std::max<std::size_t>(100, 2 * b.size()), 1e-14 * std::max(norm, 1.), 0};
            auto result = utils::conjugate_gradient({offsets, columns, values}, b, options);
            if (result.stop != CgStop::converged)
                throw NumericalError("Harmonic chart solve failed");
            return std::move(result.solution);
        };
        // Both right-hand sides use the same immutable Laplacian and boundary data.
        const auto launch = vertices.size() >= 512 && thread_budget() > 1 ? std::launch::async : std::launch::deferred;
        auto v = std::async(launch, solve, 1);
        const auto u_solution = solve(0);
        const auto v_solution = v.get();
        for (std::size_t i = 0; i < vertices.size(); ++i)
            uv[vertices[i]] = {u_solution[i], v_solution[i]};
        return uv;
    }

    std::vector<Point3> SurfaceBuilder::embed_overlapping_charts(const DiskCut &cut, const HalfEdgeMesh &topology)
    {
        const auto n = topology.vertex_count();
        auto free = cut.inside;
        for (const Index v : cut.boundary)
            free[v] = false;
        const auto interior = std::count(free.begin(), free.end(), 1);
        if (!interior || interior + cut.boundary.size() >= n)
            return {};
        const double phi = std::acos(1. - 2. * interior / n);
        const double radius = 2 * std::tan(phi / 2);
        std::vector<Point2> uv(n);
        for (std::size_t i = 0; i < n; ++i)
            uv[i].fill(-1. + i * (2. / (n - 1)));
        for (std::size_t i = 0; i < cut.boundary.size(); ++i)
            uv[cut.boundary[i]] = circle_point(i, cut.boundary.size(), radius);
        const auto solve = [&]()
        {
            uv = orient_chart(solve_harmonic_chart(topology, free, std::move(uv)), topology.triangles().front());
        };
        solve();
        for (std::size_t i = 0; i < n; ++i)
        {
            free[i] = !free[i] || std::hypot(uv[i][0], uv[i][1]) > 0.7 * radius;
            uv[i] = change_chart(uv[i], true, false);
        }
        if (std::count(free.begin(), free.end(), 0) < 3)
            return {};
        solve();
        std::vector<double> radii(n);
        for (int pass = 0; pass < 4; ++pass)
        {
            for (std::size_t i = 0; i < n; ++i)
            {
                uv[i] = change_chart(uv[i], pass != 0, pass == 0 || pass == 2);
                radii[i] = std::hypot(uv[i][0], uv[i][1]);
            }
            const auto cutoff = radii.begin() + std::size_t(0.9 * n);
            std::nth_element(radii.begin(), cutoff, radii.end());
            for (std::size_t i = 0; i < n; ++i)
                free[i] = std::hypot(uv[i][0], uv[i][1]) < *cutoff;
            if (std::count(free.begin(), free.end(), 0) >= 3)
                solve();
        }
        std::vector<Point3> knots;
        knots.reserve(n);
        for (const auto &p : uv)
        {
            const auto s = utils::lift_from_chart(p, {});
            knots.push_back({s[1], s[2], s[0]});
        }
        return knots;
    }

    std::vector<Point3> SurfaceBuilder::embed_polar_disk(const HalfEdgeMesh &topology)
    {
        const auto pole = topology.triangles().front()[0];
        std::vector<Triangle> faces;
        for (const auto &t : topology.triangles())
            if (std::find(t.begin(), t.end(), pole) != t.end())
                faces.push_back(t);
        const HalfEdgeMesh fan(topology.vertex_count(), std::move(faces));
        const auto loop = chart_boundary(fan, fan.boundary_loops().front());
        std::vector<std::uint8_t> free(topology.vertex_count(), 1);
        std::vector<Point2> uv(free.size());
        free[pole] = 0;
        for (std::size_t i = 0; i < loop.size(); ++i)
        {
            free[loop[i]] = 0;
            uv[loop[i]] = circle_point(i, loop.size(), 1.);
        }
        uv = orient_chart(solve_harmonic_chart(topology, free, std::move(uv)), topology.triangles().front());
        std::vector<Point3> knots;
        knots.reserve(uv.size());
        for (const auto &[x, y] : uv)
        {
            const double norm = std::hypot(x, y, 1.);
            // Keep every control node away from the stereographic chart singularity at +Z.
            knots.push_back({-1 / norm, y / norm, -x / norm});
        }
        knots[pole] = {1, 0, 0};
        return knots;
    }

    std::optional<TriangleMesh> SurfaceBuilder::orient_reference_mesh(std::vector<Point3> knots,
                                                                      const std::span<const Triangle> triangles)
    {
        if (knots.empty())
            return {};
        double area = 0;
        int sign = 0;
        for (const auto &t : triangles)
        {
            const auto &a = knots[t[0]], &b = knots[t[1]], &c = knots[t[2]];
            // Local edge vectors retain the sign of small spherical triangles near a pole.
            Point3 u{}, v{};
            for (int k = 0; k < 3; ++k)
            {
                u[k] = b[k] - a[k];
                v[k] = c[k] - a[k];
            }
            const double det = a[0] * (u[1] * v[2] - u[2] * v[1]) +
                               a[1] * (u[2] * v[0] - u[0] * v[2]) +
                               a[2] * (u[0] * v[1] - u[1] * v[0]);
            if (!std::isfinite(det) || det == 0 || sign * det < 0)
                return {};
            sign = det > 0 ? 1 : -1;
            double denominator = 1;
            for (int k = 0; k < 3; ++k)
                denominator += a[k] * b[k] + b[k] * c[k] + c[k] * a[k];
            area += 2 * std::atan2(std::abs(det), denominator);
        }
        if (!(std::abs(area - 4 * std::numbers::pi) < 1e-8))
            return {};
        if (sign < 0)
            for (auto &p : knots)
                p[0] = -p[0];
        return TriangleMesh{std::move(knots), {triangles.begin(), triangles.end()}};
    }

    TriangleMesh SurfaceBuilder::initialize_knots(const HalfEdgeMesh &topology)
    {
        if (const auto cut = split_into_disks(topology))
        {
            try
            {
                if (auto mesh =
                        orient_reference_mesh(embed_overlapping_charts(*cut, topology), topology.triangles()))
                    return std::move(*mesh);
            }
            catch (const NumericalError &)
            {
                // A singular overlapping chart can still admit a polar-disk embedding.
            }
        }
        if (auto mesh = orient_reference_mesh(embed_polar_disk(topology), topology.triangles()))
            return std::move(*mesh);
        throw NumericalError("Reference knots do not cover the unit sphere exactly once");
    }

    std::vector<double> SurfaceBuilder::compute_support_thresholds(const std::span<const Point3> knots,
                                                                   const std::size_t influence_count)
    {
        std::vector<Index> indices(knots.size());
        std::iota(indices.begin(), indices.end(), 0);
        std::sort(indices.begin(), indices.end(), [&](Index a, Index b)
                  { return knots[a][0] < knots[b][0]; });
        std::vector<std::size_t> ranks(knots.size());
        for (std::size_t i = 0; i < indices.size(); ++i)
            ranks[indices[i]] = i;
        return utils::map_rows(knots.size(), [&](const auto i)
                               {
            const auto &p = knots[i];
            std::priority_queue<double> nearest;
            for (const int step : {-1, 1}) {
                for (auto j = static_cast<std::ptrdiff_t>(ranks[i]) + step;
                     j >= 0 && std::size_t(j) < indices.size(); j += step) {
                    const auto &q = knots[indices[j]];
                    const double dx = q[0] - p[0];
                    if (nearest.size() == influence_count && dx * dx >= nearest.top())
                        break;
                    const double dy = q[1] - p[1], dz = q[2] - p[2];
                    const double squared = dx * dx + dy * dy + dz * dz;
                    if (nearest.size() == influence_count && squared >= nearest.top())
                        continue;
                    if (nearest.size() == influence_count)
                        nearest.pop();
                    nearest.push(squared);
                }
            }
            const double radius = std::sqrt(nearest.top());
            if (!(radius > 0))
                throw NumericalError("Coincident reference knots");
            return radius; });
    }

    SurfaceState SurfaceBuilder::build(TriangleMesh mesh, const SurfaceOptions &options,
                                       SymmetryMap correspondence) const
    {
        if (options.influence_count == 0 || options.influence_count >= mesh.vertices.size())
            throw std::invalid_argument("Influence count must be between one and the number of other knots");
        for (const auto &p : mesh.vertices)
            for (const double x : p)
                if (!std::isfinite(x))
                    throw std::invalid_argument("Nonfinite control point");
        const HalfEdgeMesh topology(mesh.vertices.size(), std::move(mesh.triangles));
        validate_control_mesh(topology);
        auto reference = initialize_knots(topology);
        auto thresholds = compute_support_thresholds(reference.vertices, options.influence_count);
        SupportIndex index(reference.vertices, thresholds);
        mesh.triangles = std::move(reference.triangles);
        return {{std::move(mesh), std::move(reference.vertices), std::move(thresholds), std::move(correspondence),
                 options},
                std::move(index)};
    }
} // namespace cpgeo::detail
