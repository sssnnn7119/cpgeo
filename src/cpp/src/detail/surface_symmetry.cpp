#include "detail/surface_symmetry.h"
#include "half_edge_mesh.h"
#include "types/numerical_error.h"
#include "types/mesh_cut.h"
#include "utils/triangulation.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <optional>
#include <set>
#include <tuple>

namespace cpgeo::detail
{
    namespace
    {
        constexpr double turn = 2 * std::numbers::pi;

        Point3 difference(const Point3 &a, const Point3 &b)
        {
            return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
        }

        double dot(const Point3 &a, const Point3 &b)
        {
            return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        }

        double length(const Point3 &p)
        {
            return std::sqrt(dot(p, p));
        }

        Point3 normal(const Point3 &a, const Point3 &b, const Point3 &c)
        {
            const auto u = difference(b, a), v = difference(c, a);
            return {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
        }

        // For a closed input every edge occurs twice, so the face-edge mean equals the unique-edge mean.
        double mean_edge(MeshView mesh)
        {
            double sum = 0;
            for (const auto &t : mesh.triangles)
                for (int k = 0; k < 3; ++k)
                    sum += length(difference(mesh.vertices[t[k]], mesh.vertices[t[(k + 1) % 3]]));
            return sum / (3 * mesh.triangles.size());
        }

        // Preserve source control order, including when the cut drops the first few vertices.
        MeshCut compact(MeshView source, std::span<const Index> faces)
        {
            MeshCut cut;
            auto &result = cut.mesh;
            auto &local = cut.local_indices;
            local.assign(source.vertices.size(), -1);
            for (auto f : faces)
                for (auto v : source.triangles[f])
                    local[v] = 0;
            for (std::size_t i = 0; i < local.size(); ++i)
                if (local[i] == 0)
                {
                    local[i] = static_cast<Index>(result.vertices.size());
                    result.vertices.push_back(source.vertices[i]);
                    cut.source_indices.push_back(static_cast<Index>(i));
                }
            for (auto f : faces)
            {
                const auto t = source.triangles[f];
                result.triangles.push_back({local[t[0]], local[t[1]], local[t[2]]});
            }
            return cut;
        }

        // A cut can momentarily leave sheets touching at a single vertex. Retry a different cut.
        std::vector<std::vector<Index>> cut_loops(const TriangleMesh &mesh)
        {
            try
            {
                return HalfEdgeMesh(mesh.vertices.size(), mesh.triangles).boundary_loops();
            }
            catch (const std::invalid_argument &)
            {
                return {};
            }
        }

        SymmetricMesh finish_mesh(SymmetricMesh result)
        {
            auto &mesh = result.mesh;
            HalfEdgeMesh topology(mesh.vertices.size(), std::move(mesh.triangles));
            if (!topology.boundary_loops().empty() ||
                topology.triangles().size() != 2 * mesh.vertices.size() - 4)
                throw NumericalError("Symmetry stitching did not produce a closed genus-zero mesh");
            topology = utils::optimize_edge_flips(mesh.vertices, std::move(topology), 100);
            mesh.triangles.assign(topology.triangles().begin(), topology.triangles().end());
            return result;
        }

        Point3 rotate(const Point3 &p, double angle)
        {
            return {p[0] * std::cos(angle) - p[1] * std::sin(angle),
                    p[0] * std::sin(angle) + p[1] * std::cos(angle), p[2]};
        }

        // The two extreme intersections of source triangles with the physical rotation axis.
        using Pole = std::pair<double, Triangle>;
        std::array<std::optional<Pole>, 2> axis_poles(MeshView source)
        {
            std::array<std::optional<Pole>, 2> poles;
            for (const auto &t : source.triangles)
            {
                const auto &p = source.vertices[t[0]];
                const auto u = difference(source.vertices[t[1]], p), v = difference(source.vertices[t[2]], p);
                const double det = u[0] * v[1] - u[1] * v[0];
                if (std::abs(det) <= 1e-12)
                    continue;
                const double a = (v[0] * p[1] - v[1] * p[0]) / det, b = (u[1] * p[0] - u[0] * p[1]) / det;
                if (std::min({a, b, 1 - a - b}) < -1e-8 || std::max({a, b, 1 - a - b}) > 1 + 1e-8)
                    continue;
                const double z = p[2] + a * u[2] + b * v[2];
                if (!poles[0] || z < poles[0]->first)
                    poles[0] = Pole{z, t};
                if (!poles[1] || z > poles[1]->first)
                    poles[1] = Pole{z, t};
            }
            return poles;
        }

        // Split the sector boundary near the pole triangles, using a virtual anchor if all
        // three pole controls were discarded. The local vertex order follows source indices.
        std::size_t pole_offset(const std::optional<Pole> &pole, bool north, MeshView source,
                                const TriangleMesh &mesh, std::span<const Index> loop,
                                const std::vector<Index> &local, double mid_angle, double spacing)
        {
            if (!pole)
            {
                return std::min_element(loop.begin(), loop.end(),
                                        [&](Index a, Index b) {
                                            return north ? mesh.vertices[a][2] > mesh.vertices[b][2]
                                                         : mesh.vertices[a][2] < mesh.vertices[b][2];
                                        }) -
                       loop.begin();
            }
            double radius = std::numeric_limits<double>::infinity(), kept_radius = radius;
            std::optional<Point3> anchor;
            for (auto i : pole->second)
            {
                const auto &p = source.vertices[i];
                const double r = std::hypot(p[0], p[1]);
                radius = std::min(radius, r);
                if (local[i] >= 0 && r < kept_radius)
                {
                    kept_radius = r;
                    anchor = p;
                }
            }
            if (!anchor)
            {
                const double r = std::clamp(std::max(1e-9, .55 * radius), .6 * spacing, 1.3 * spacing);
                anchor = Point3{r * std::cos(mid_angle), r * std::sin(mid_angle), pole->first};
            }
            const auto dist = [&](Index v) { return length(difference(mesh.vertices[v], *anchor)); };
            return std::min_element(loop.begin(), loop.end(),
                                    [&](Index a, Index b) { return dist(a) < dist(b); }) -
                   loop.begin();
        }

        // Select an edge-connected sheet touching both radial sides, then maximize its area.
        std::vector<Index> sector_faces(MeshView source, const HalfEdgeMesh &topology,
                                        std::span<const double> theta, double alpha, double margin)
        {
            std::vector<bool> pending(source.triangles.size());
            for (std::size_t f = 0; f < pending.size(); ++f)
                pending[f] = std::ranges::all_of(source.triangles[f], [&](Index v) {
                    return theta[v] > margin && theta[v] < alpha - margin;
                });
            std::pair<bool, double> best{false, -1.};
            std::vector<Index> selected;
            const double band = std::max(3 * margin, 5e-8);
            std::vector<Index> visited(source.vertices.size(), -1);
            for (Index f = 0; std::size_t(f) < pending.size(); ++f)
            {
                if (!pending[f])
                    continue;
                std::vector<Index> component{f};
                pending[f] = false;
                int left = 0, right = 0;
                double area = 0;
                for (std::size_t j = 0; j < component.size(); ++j)
                {
                    const auto face = component[j];
                    const auto &t = source.triangles[face];
                    area +=
                        length(normal(source.vertices[t[0]], source.vertices[t[1]], source.vertices[t[2]]));
                    for (int k = 0; k < 3; ++k)
                    {
                        const Index v = t[k];
                        if (visited[v] != f)
                        {
                            visited[v] = f;
                            left += theta[v] <= band;
                            right += alpha - theta[v] <= band;
                        }
                        const auto adjacent = topology.twin(3 * face + k) / 3;
                        if (pending[adjacent])
                        {
                            pending[adjacent] = false;
                            component.push_back(adjacent);
                        }
                    }
                }
                const std::pair key{left >= 2 && right >= 2, area};
                if (key > best)
                {
                    best = key;
                    selected = std::move(component);
                }
            }
            return selected;
        }

        // Recover source faces behind interior cut loops. The main seam bounds the
        // exterior component; flooding from its unused side leaves only enclosed holes.
        std::vector<Index> restore_interior(MeshView source, const HalfEdgeMesh &topology,
                                            std::span<const Index> selected, const std::vector<Index> &local,
                                            std::span<const Index> seam)
        {
            std::vector<bool> blocked(source.triangles.size());
            for (auto f : selected)
                blocked[f] = true;
            std::vector<Index> outside;
            for (auto f : selected)
            {
                const auto &t = source.triangles[f];
                for (int k = 0; k < 3; ++k)
                    if (local[t[k]] == seam[0] && local[t[(k + 1) % 3]] == seam[1])
                        outside.push_back(topology.twin(3 * f + k) / 3);
            }
            if (outside.size() != 1)
                throw NumericalError("Invalid sector boundary");
            blocked[outside.front()] = true;
            for (std::size_t i = 0; i < outside.size(); ++i)
                for (int k = 0; k < 3; ++k)
                {
                    auto f = topology.twin(3 * outside[i] + k) / 3;
                    if (!blocked[f])
                    {
                        blocked[f] = true;
                        outside.push_back(f);
                    }
                }
            std::vector<Index> result(selected.begin(), selected.end());
            for (Index f = 0; std::size_t(f) < blocked.size(); ++f)
                if (!blocked[f])
                    result.push_back(f);
            return result;
        }
    } // namespace

    MirrorHalf SurfaceSymmetry::extract_mirror_half(MeshView source, const SymmetryMirrorOptions &options)
    {
        const int axis = 2 - static_cast<int>(options.plane);
        if (axis < 0 || axis > 2 || !std::isfinite(options.plane_offset))
            throw std::invalid_argument("Invalid mirror plane");
        const double sign = options.keep_positive ? 1. : -1.;
        std::vector<double> clearance;
        for (const auto &t : source.triangles)
        {
            const auto distance = [&](Index i) {
                return sign * (source.vertices[i][axis] - options.plane_offset);
            };
            clearance.push_back(std::min({distance(t[0]), distance(t[1]), distance(t[2])}));
        }
        for (double margin = .1 * mean_edge(source);;)
        {
            std::vector<Index> retained;
            double next = 0;
            for (Index f = 0; std::size_t(f) < clearance.size(); ++f)
            {
                if (clearance[f] > margin)
                    retained.push_back(f);
                else
                    next = std::max(next, clearance[f]);
            }
            auto mesh = compact(source, retained).mesh;
            auto loops = cut_loops(mesh);
            if (loops.size() == 1)
                return {std::move(mesh), std::move(loops.front())};
            if (next <= 0)
                throw std::invalid_argument("Mirror cut requires one simple boundary loop");
            margin = std::min(.5 * margin, std::nextafter(next, 0.));
        }
    }

    SymmetricMesh SurfaceSymmetry::reflect_and_stitch(const MirrorHalf &half,
                                                      const SymmetryMirrorOptions &options)
    {
        SymmetricMesh result{half.mesh, {2, {}}};
        const int axis = 2 - static_cast<int>(options.plane);
        if (half.mesh.vertices.size() > std::numeric_limits<Index>::max() / 2)
            throw std::length_error("Mirror mesh too large");
        const Index n = static_cast<Index>(half.mesh.vertices.size());
        for (Index i = 0; i < n; ++i)
        {
            auto p = half.mesh.vertices[i];
            p[axis] = 2 * options.plane_offset - p[axis];
            result.mesh.vertices.push_back(p);
            result.correspondence.control_point_indices.insert(
                result.correspondence.control_point_indices.end(), {i, i + n});
        }
        auto &faces = result.mesh.triangles;
        for (auto t : half.mesh.triangles)
            faces.push_back({t[2] + n, t[1] + n, t[0] + n});
        const auto &loop = half.boundary_loop;
        for (std::size_t i = 0; i < loop.size(); ++i)
        {
            const auto a = loop[i], b = loop[(i + 1) % loop.size()];
            faces.push_back({b, a, a + n});
            faces.push_back({b + n, b, a + n});
        }
        return finish_mesh(std::move(result));
    }

    SymmetricMesh SurfaceSymmetry::mirror(const SurfaceSnapshot &source,
                                          const SymmetryMirrorOptions &options) const
    {
        const auto &mesh = source.control_mesh;
        return reflect_and_stitch(extract_mirror_half({mesh.vertices, mesh.triangles}, options), options);
    }

    RotationSector SurfaceSymmetry::extract_rotation_sector(MeshView source,
                                                            const SymmetryRotationalOptions &options)
    {
        if (options.periods < 2 || options.periods > std::size_t(std::numeric_limits<Index>::max()) / 3)
            throw std::invalid_argument("Invalid rotation period count for the source mesh");
        const double alpha = turn / options.periods;
        const auto poles = axis_poles(source);
        const HalfEdgeMesh topology(source.vertices.size(),
                                    {source.triangles.begin(), source.triangles.end()});
        std::vector<double> azimuth;
        double radius = 0;
        std::size_t count = 0;
        for (const auto &p : source.vertices)
        {
            azimuth.push_back(std::atan2(p[1], p[0]));
            const double r = std::hypot(p[0], p[1]);
            if (r > 1e-8)
            {
                radius += r;
                ++count;
            }
        }
        const double source_spacing = mean_edge(source);
        const double margin = std::max(
            1e-6, std::min(.24 * alpha, std::max(1e-8, .2 * source_spacing / (count ? radius / count : 1.))));
        const std::size_t phases = std::max<std::size_t>(8, options.periods);
        std::tuple<std::size_t, std::size_t, double> best;
        std::optional<RotationSector> result;
        for (std::size_t phase_id = 0; phase_id < phases; ++phase_id)
        {
            const double phase = alpha * phase_id / phases;
            std::vector<double> theta;
            for (auto a : azimuth)
            {
                a -= phase;
                theta.push_back(a < 0 ? a + turn : a);
            }
            double eps = margin;
            for (int trial = 0; trial < 18; ++trial, eps *= .5)
            {
                auto selected = sector_faces(source, topology, theta, alpha, eps);
                if (selected.empty())
                    continue;
                auto cut = compact(source, selected);
                auto &mesh = cut.mesh;
                auto loops = cut_loops(mesh);
                if (loops.empty())
                    continue;
                const auto &local = cut.local_indices;
                const auto &ids = cut.source_indices;
                const auto seam_score = [&](const auto &loop) {
                    int l = 0, r = 0;
                    for (auto i : loop)
                    {
                        l += theta[ids[i]] <= std::max(3 * eps, 5e-8);
                        r += alpha - theta[ids[i]] <= std::max(3 * eps, 5e-8);
                    }
                    return std::tuple{std::min(l, r), l + r, loop.size()};
                };
                const auto &loop =
                    *std::max_element(loops.begin(), loops.end(), [&](const auto &a, const auto &b) {
                        return seam_score(a) < seam_score(b);
                    });
                const double spacing = mean_edge({mesh.vertices, mesh.triangles});
                const auto south =
                    pole_offset(poles[0], false, source, mesh, loop, local, phase + alpha / 2, spacing);
                const auto north =
                    pole_offset(poles[1], true, source, mesh, loop, local, phase + alpha / 2, spacing);
                if (south == north)
                    continue;
                const auto path = [&](bool forward) {
                    std::vector<Index> chain;
                    for (auto j = south;; j = (j + (forward ? 1 : loop.size() - 1)) % loop.size())
                    {
                        chain.push_back(loop[j]);
                        if (j == north)
                            return chain;
                    }
                };
                auto left = path(true), right = path(false);
                const auto mean_angle = [&](const auto &chain) {
                    double total = 0;
                    for (auto i : chain)
                        total += theta[ids[i]];
                    return total / chain.size();
                };
                if (mean_angle(left) > mean_angle(right))
                    std::swap(left, right);
                if (loops.size() > 1)
                {
                    selected = restore_interior(source, topology, selected, local, loop);
                    auto restored = compact(source, selected);
                    if (cut_loops(restored.mesh).size() != 1)
                        continue;
                    for (auto &i : left)
                        i = restored.local_indices[ids[i]];
                    for (auto &i : right)
                        i = restored.local_indices[ids[i]];
                    mesh = std::move(restored.mesh);
                }
                double area = 0;
                for (auto t : mesh.triangles)
                    area += length(normal(mesh.vertices[t[0]], mesh.vertices[t[1]], mesh.vertices[t[2]]));
                const auto key = std::tuple{
                    loops.size() - 1,
                    std::max(left.size(), right.size()) - std::min(left.size(), right.size()), -area};
                if (!result || key < best)
                {
                    best = key;
                    result =
                        RotationSector{std::move(mesh), std::move(left), std::move(right), source_spacing};
                }
                break;
            }
        }
        if (!result)
            throw NumericalError("Cannot extract an open rotation sector from complete source triangles");
        return std::move(*result);
    }

    namespace
    {
        // Choose a path across the two boundary chains. Each step adds one triangle.
        // Maximize the worst triangle angle subject to the old 60-degree dihedral limit.
        std::vector<Triangle> zipper(std::span<const Index> right, std::span<const Index> left,
                                     std::span<const Point3> points)
        {
            const auto m = right.size(), n = left.size();
            if (m > std::numeric_limits<std::size_t>::max() / n)
                throw std::length_error("Seam too large");
            std::vector<std::array<double, 2>> score(m * n, {-1., -1.});
            std::vector<std::array<int, 2>> previous(m * n);
            const auto tri = [&](std::size_t i, std::size_t j, int step) -> Triangle {
                return step == 0 ? Triangle{right[i - 1], right[i], left[j]}
                                 : Triangle{right[i], left[j], left[j - 1]};
            };
            const auto face_normal = [&](Triangle t) {
                return normal(points[t[0]], points[t[1]], points[t[2]]);
            };
            for (std::size_t i = 0; i < m; ++i)
                for (std::size_t j = 0; j < n; ++j)
                {
                    for (int step = 0; step < 2; ++step)
                    {
                        if ((step == 0 && !i) || (step == 1 && !j))
                            continue;
                        const auto pi = i - (step == 0), pj = j - (step == 1);
                        const auto t = tri(i, j, step);
                        const auto norm = face_normal(t);
                        const double area = length(norm);
                        if (area == 0)
                            continue;
                        // The smallest angle is opposite the shortest edge.
                        std::array<double, 3> sides;
                        for (int k = 0; k < 3; ++k)
                            sides[k] = length(difference(points[t[k]], points[t[(k + 1) % 3]]));
                        std::sort(sides.begin(), sides.end());
                        const double quality = std::atan2(
                            2 * area, sides[1] * sides[1] + sides[2] * sides[2] - sides[0] * sides[0]);
                        if (!pi && !pj)
                        {
                            score[i * n + j][step] = quality;
                            continue;
                        }
                        for (int last = 0; last < 2; ++last)
                        {
                            const double candidate = std::min(quality, score[pi * n + pj][last]);
                            if (candidate <= score[i * n + j][step])
                                continue;
                            const auto prior = face_normal(tri(pi, pj, last));
                            if (dot(norm, prior) < .5 * area * length(prior))
                                continue;
                            score[i * n + j][step] = candidate;
                            previous[i * n + j][step] = last;
                        }
                    }
                }
            std::vector<Triangle> faces;
            if (std::max(score.back()[0], score.back()[1]) >= 0)
            {
                int step = score.back()[0] >= score.back()[1] ? 0 : 1;
                for (std::size_t i = m - 1, j = n - 1; i || j;)
                {
                    faces.push_back(tri(i, j, step));
                    const auto last = previous[i * n + j][step];
                    if (step == 0)
                        --i;
                    else
                        --j;
                    step = last;
                }
                std::reverse(faces.begin(), faces.end());
            }
            else
            {
                // Same fallback as the original zipper: advance along the shorter diagonal.
                for (std::size_t i = 0, j = 0; i + 1 < m || j + 1 < n;)
                {
                    if (j + 1 == n ||
                        (i + 1 < m && length(difference(points[right[i + 1]], points[left[j]])) <=
                                          length(difference(points[right[i]], points[left[j + 1]]))))
                    {
                        ++i;
                        faces.push_back(tri(i, j, 0));
                    }
                    else
                    {
                        ++j;
                        faces.push_back(tri(i, j, 1));
                    }
                }
            }
            return faces;
        }

        // Cap in reverse boundary winding, using existing vertices. Skip diagonals
        // already in the mesh so that capping a nonconvex ring stays manifold.
        SymmetricMesh seal_poles(SymmetricMesh result, double spacing)
        {
            auto &mesh = result.mesh;
            const auto periods = result.correspondence.column_count;
            auto loops = HalfEdgeMesh(mesh.vertices.size(), mesh.triangles).boundary_loops();
            if (loops.empty())
                return result;
            std::vector<bool> remove(mesh.vertices.size());
            for (const auto &loop : loops)
            {
                double perimeter = 0;
                for (std::size_t i = 0; i < loop.size(); ++i)
                    perimeter += length(
                        difference(mesh.vertices[loop[i]], mesh.vertices[loop[(i + 1) % loop.size()]]));
                if (loop.size() <= periods && perimeter < .3 * periods * spacing)
                    for (auto v : loop)
                        remove[v] = true;
            }
            if (std::ranges::find(remove, true) != remove.end())
            {
                std::vector<Index> retained;
                for (Index f = 0; std::size_t(f) < mesh.triangles.size(); ++f)
                    if (std::ranges::none_of(mesh.triangles[f], [&](Index v) { return remove[v]; }))
                        retained.push_back(f);
                if (!retained.empty())
                {
                    auto remaining = compact({mesh.vertices, mesh.triangles}, retained);
                    const auto &remap = remaining.local_indices;
                    auto &groups = result.correspondence.control_point_indices;
                    std::vector<Index> kept;
                    for (std::size_t i = 0; i < groups.size(); i += periods)
                    {
                        for (const auto v : std::span(groups).subspan(i, periods))
                        {
                            if ((remap[v] >= 0) != (remap[groups[i]] >= 0))
                                throw NumericalError("Partial polar orbit");
                            if (remap[v] >= 0)
                                kept.push_back(remap[v]);
                        }
                    }
                    groups = std::move(kept);
                    mesh = std::move(remaining.mesh);
                    loops = HalfEdgeMesh(mesh.vertices.size(), mesh.triangles).boundary_loops();
                }
            }
            std::set<std::pair<Index, Index>> edges;
            for (const auto &t : mesh.triangles)
                for (int k = 0; k < 3; ++k)
                    edges.insert(std::minmax(t[k], t[(k + 1) % 3]));
            for (auto &loop : loops)
            {
                while (loop.size() > 3)
                {
                    const auto n = loop.size();
                    std::size_t i = 0;
                    for (; i < n; ++i)
                    {
                        const auto a = loop[(i + n - 1) % n], b = loop[i], c = loop[(i + 1) % n];
                        if (!edges.insert(std::minmax(a, c)).second)
                            continue;
                        mesh.triangles.push_back({c, b, a});
                        loop.erase(loop.begin() + i);
                        break;
                    }
                    if (i == n)
                        throw NumericalError("Cannot close polar boundary");
                }
                mesh.triangles.push_back({loop[2], loop[1], loop[0]});
            }
            return result;
        }
    } // namespace

    SymmetricMesh SurfaceSymmetry::rotate_and_stitch(const RotationSector &sector,
                                                     const SymmetryRotationalOptions &options)
    {
        const auto count = options.periods, m = sector.mesh.vertices.size();
        if (m > std::numeric_limits<Index>::max() / count)
            throw std::length_error("Rotation mesh too large");
        SymmetricMesh result{{}, {count, {}}};
        auto &mesh = result.mesh;
        for (std::size_t k = 0; k < count; ++k)
        {
            const auto offset = static_cast<Index>(k * m);
            for (const auto &p : sector.mesh.vertices)
                mesh.vertices.push_back(rotate(p, turn * k / count));
            for (const auto &t : sector.mesh.triangles)
                mesh.triangles.push_back({offset + t[0], offset + t[1], offset + t[2]});
        }
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t k = 0; k < count; ++k)
                result.correspondence.control_point_indices.push_back(static_cast<Index>(k * m + i));
        auto left = sector.left_seam;
        for (auto &i : left)
            i += static_cast<Index>(m);
        auto strip = zipper(sector.right_seam, left, mesh.vertices);
        const HalfEdgeMesh topology(m, sector.mesh.triangles);
        const auto a = sector.right_seam[0], b = sector.right_seam[1];
        const bool reverse = topology.origin(topology.next(topology.outgoing(a))) == b;
        for (std::size_t k = 0; k < count; ++k)
            for (auto t : strip)
            {
                for (auto &v : t)
                    v = static_cast<Index>((v + k * m) % (count * m));
                if (reverse)
                    std::swap(t[0], t[1]);
                mesh.triangles.push_back(t);
            }
        return finish_mesh(seal_poles(std::move(result), sector.mean_edge_length));
    }

    SymmetricMesh SurfaceSymmetry::rotational(const SurfaceSnapshot &source,
                                              const SymmetryRotationalOptions &options) const
    {
        const auto &mesh = source.control_mesh;
        return rotate_and_stitch(extract_rotation_sector({mesh.vertices, mesh.triangles}, options), options);
    }
} // namespace cpgeo::detail
