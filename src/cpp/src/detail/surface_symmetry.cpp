#include "detail/surface_symmetry.h"
#include "half_edge_mesh.h"
#include "types/numerical_error.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numbers>
#include <set>

namespace cpgeo::detail
{
    // Clip in physical space. Cache intersections by input edge to preserve connectivity.
    static TriangleMesh clip(MeshView mesh, const Point3 &normal, double offset)
    {
        TriangleMesh result;
        std::vector<Index> retained(mesh.vertices.size(), -1);
        std::vector<double> distances;
        double scale = std::abs(offset);
        for (const auto &p : mesh.vertices)
            for (int k = 0; k < 3; ++k)
                scale = std::max(scale, std::abs(p[k] * normal[k]));
        const double epsilon = scale * 64 * std::numeric_limits<double>::epsilon();
        for (const auto &p : mesh.vertices)
        {
            const double d = p[0] * normal[0] + p[1] * normal[1] + p[2] * normal[2] - offset;
            distances.push_back(std::abs(d) <= epsilon ? 0 : d);
        }
        const auto original = [&](Index i) {
            if (retained[i] < 0)
            {
                retained[i] = static_cast<Index>(result.vertices.size());
                result.vertices.push_back(mesh.vertices[i]);
            }
            return retained[i];
        };
        std::map<std::pair<Index, Index>, Index> cuts;
        const auto crossing = [&](Index a, Index b) {
            if (distances[a] == 0)
                return original(a);
            if (distances[b] == 0)
                return original(b);
            const auto [it, added] =
                cuts.try_emplace(std::minmax(a, b), static_cast<Index>(result.vertices.size()));
            if (added)
            {
                const double t = distances[a] / (distances[a] - distances[b]);
                Point3 point{};
                for (int k = 0; k < 3; ++k)
                    point[k] = std::lerp(mesh.vertices[a][k], mesh.vertices[b][k], t);
                result.vertices.push_back(point);
            }
            return it->second;
        };
        for (const auto &t : mesh.triangles)
        {
            if (std::none_of(t.begin(), t.end(), [&](Index i) { return distances[i] > 0; }))
                continue;
            std::vector<Index> polygon;
            for (int k = 0; k < 3; ++k)
            {
                const auto a = t[k], b = t[(k + 1) % 3];
                if (distances[a] >= 0)
                    polygon.push_back(original(a));
                if (distances[a] * distances[b] < 0)
                    polygon.push_back(crossing(a, b));
            }
            for (std::size_t k = 2; k < polygon.size(); ++k)
                result.triangles.push_back({polygon[0], polygon[k - 1], polygon[k]});
        }
        if (result.triangles.empty())
            throw std::invalid_argument("Symmetry plane misses the retained surface");
        return result;
    }

    MirrorHalf SurfaceSymmetry::extract_mirror_half(MeshView mesh, const SymmetryMirrorOptions &options)
    {
        const int axis = 2 - static_cast<int>(options.plane);
        if (axis < 0 || axis > 2 || !std::isfinite(options.plane_offset))
            throw std::invalid_argument("Invalid mirror plane");
        Point3 normal{};
        normal[axis] = options.keep_positive ? 1. : -1.;
        auto half = clip(mesh, normal, options.plane_offset * normal[axis]);
        const auto loops = HalfEdgeMesh(half.vertices.size(), half.triangles).boundary_loops();
        if (loops.empty())
            throw std::invalid_argument("Mirror plane must intersect the control mesh");
        std::vector<Index> seam;
        for (const auto &loop : loops)
            for (auto i : loop)
            {
                half.vertices[i][axis] = options.plane_offset;
                seam.push_back(i);
            }
        return {std::move(half), std::move(seam)};
    }

    SymmetricMesh SurfaceSymmetry::reflect_and_stitch(const MirrorHalf &half,
                                                      const SymmetryMirrorOptions &options)
    {
        SymmetricMesh result{half.mesh, {2, {}}};
        const int axis = 2 - static_cast<int>(options.plane);
        std::vector<Index> other(half.mesh.vertices.size(), -1);
        for (auto i : half.boundary_loop)
            other[i] = i;
        for (Index i = 0; std::size_t(i) < other.size(); ++i)
        {
            if (other[i] < 0)
            {
                auto p = half.mesh.vertices[i];
                p[axis] = 2 * options.plane_offset - p[axis];
                other[i] = static_cast<Index>(result.mesh.vertices.size());
                result.mesh.vertices.push_back(p);
            }
            result.correspondence.control_point_indices.insert(
                result.correspondence.control_point_indices.end(), {i, other[i]});
        }
        for (const auto &t : half.mesh.triangles)
            result.mesh.triangles.push_back({other[t[0]], other[t[2]], other[t[1]]});
        return result;
    }

    SymmetricMesh SurfaceSymmetry::mirror(const SurfaceSnapshot &source,
                                          const SymmetryMirrorOptions &options) const
    {
        const auto &mesh = source.control_mesh;
        return reflect_and_stitch(extract_mirror_half({mesh.vertices, mesh.triangles}, options), options);
    }

    // The retained sector can contain disconnected slivers at a re-entrant
    // end cap. Use the largest edge-connected sheet, as in the sector builder.
    static TriangleMesh dominant_component(TriangleMesh mesh)
    {
        const HalfEdgeMesh topology(mesh.vertices.size(), mesh.triangles);
        std::vector<bool> seen(mesh.triangles.size());
        std::vector<Index> largest;
        double best = -1;
        for (Index f = 0; std::size_t(f) < seen.size(); ++f)
        {
            if (seen[f])
                continue;
            std::vector<Index> group{f};
            seen[f] = true;
            double area = 0;
            for (std::size_t i = 0; i < group.size(); ++i)
            {
                const auto &tri = mesh.triangles[group[i]];
                const auto a = mesh.vertices[tri[0]], b = mesh.vertices[tri[1]], c = mesh.vertices[tri[2]];
                Point3 cross{};
                for (int k = 0; k < 3; ++k)
                {
                    const int u = (k + 1) % 3, v = (k + 2) % 3;
                    cross[k] = (b[u] - a[u]) * (c[v] - a[v]) - (b[v] - a[v]) * (c[u] - a[u]);
                    const auto edge = topology.twin(3 * group[i] + k);
                    if (edge >= 0 && !seen[edge / 3])
                    {
                        seen[edge / 3] = true;
                        group.push_back(edge / 3);
                    }
                }
                area += std::hypot(cross[0], cross[1], cross[2]);
            }
            if (group.size() == seen.size())
                return mesh;
            if (area > best)
            {
                best = area;
                largest = std::move(group);
            }
        }
        TriangleMesh result;
        std::vector<Index> local(mesh.vertices.size(), -1);
        for (auto f : largest)
        {
            auto tri = mesh.triangles[f];
            for (auto &v : tri)
            {
                if (local[v] < 0)
                {
                    local[v] = static_cast<Index>(result.vertices.size());
                    result.vertices.push_back(mesh.vertices[v]);
                }
                v = local[v];
            }
            result.triangles.push_back(tri);
        }
        return result;
    }

    RotationSector SurfaceSymmetry::extract_rotation_sector(MeshView source,
                                                            const SymmetryRotationalOptions &options)
    {
        if (options.periods < 2 || options.periods > std::size_t(std::numeric_limits<Index>::max()))
            throw std::invalid_argument("Invalid rotation period count");
        const double angle = 2 * std::numbers::pi / options.periods;
        auto half = clip(source, {0, 1, 0}, 0);
        auto mesh = options.periods == 2
                        ? std::move(half)
                        : clip({half.vertices, half.triangles}, {std::sin(angle), -std::cos(angle), 0}, 0);
        mesh = dominant_component(std::move(mesh));
        // A half-turn clips with just one plane. Insert a pole where its seam crosses the axis.
        if (options.periods == 2)
        {
            const auto loops = HalfEdgeMesh(mesh.vertices.size(), mesh.triangles).boundary_loops();
            std::map<std::pair<Index, Index>, Index> poles;
            for (const auto &loop : loops)
                for (std::size_t i = 0; i < loop.size(); ++i)
                {
                    const auto a = loop[i], b = loop[(i + 1) % loop.size()];
                    const auto p = mesh.vertices[a], q = mesh.vertices[b];
                    if (p[0] * q[0] >= 0)
                        continue;
                    poles[std::minmax(a, b)] = static_cast<Index>(mesh.vertices.size());
                    mesh.vertices.push_back({0, 0, std::lerp(p[2], q[2], p[0] / (p[0] - q[0]))});
                }
            std::vector<Triangle> triangles;
            for (const auto &t : mesh.triangles)
            {
                bool split = false;
                for (int k = 0; k < 3; ++k)
                {
                    const auto a = t[k], b = t[(k + 1) % 3], c = t[(k + 2) % 3];
                    if (auto it = poles.find(std::minmax(a, b)); it != poles.end())
                    {
                        triangles.push_back({a, it->second, c});
                        triangles.push_back({it->second, b, c});
                        split = true;
                        break;
                    }
                }
                if (!split)
                    triangles.push_back(t);
            }
            mesh.triangles = std::move(triangles);
        }
        const auto loops = HalfEdgeMesh(mesh.vertices.size(), mesh.triangles).boundary_loops();
        if (loops.size() != 1)
            throw NumericalError("Rotation sector requires one connected seam");
        double extent = 0;
        for (const auto &p : mesh.vertices)
            extent = std::max(extent, std::hypot(p[0], p[1]));
        const auto &loop = loops.front();
        std::vector<std::size_t> poles;
        for (std::size_t i = 0; i < loop.size(); ++i)
        {
            const auto &p = mesh.vertices[loop[i]];
            if (std::hypot(p[0], p[1]) <= extent * 1e-13)
                poles.push_back(i);
        }
        if (poles.size() != 2)
            throw NumericalError("Rotation sector requires two axial intersections");
        if (mesh.vertices[loop[poles[0]]][2] > mesh.vertices[loop[poles[1]]][2])
            std::swap(poles[0], poles[1]);
        const auto chain = [&](int step) {
            std::vector<Index> path;
            for (auto i = poles[0];; i = (i + loop.size() + step) % loop.size())
            {
                path.push_back(loop[i]);
                if (i == poles[1])
                    break;
            }
            return path;
        };
        auto left = chain(1), right = chain(-1);
        const auto aligned = [&](const auto &path) {
            double sum = 0;
            for (auto v : path)
                sum += mesh.vertices[v][0];
            double radius = 0;
            for (auto v : path)
                radius += std::hypot(mesh.vertices[v][0], mesh.vertices[v][1]);
            return radius ? sum / radius : 0.;
        };
        if (aligned(left) < aligned(right))
            std::swap(left, right);
        return {std::move(mesh), std::move(left), std::move(right)};
    }

    SymmetricMesh SurfaceSymmetry::rotate_and_stitch(const RotationSector &sector,
                                                     const SymmetryRotationalOptions &options)
    {
        auto mesh = sector.mesh;
        const auto &left = sector.left_seam, &right = sector.right_seam;
        const auto arclength = [&](const auto &path) {
            std::vector<double> t{0};
            for (std::size_t i = 1; i < path.size(); ++i)
            {
                const auto &a = mesh.vertices[path[i - 1]], &b = mesh.vertices[path[i]];
                t.push_back(t.back() + std::hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]));
            }
            const auto length = t.back();
            if (!(length > 0))
                throw NumericalError("Empty rotation seam");
            for (auto &x : t)
                x /= length;
            return t;
        };
        const auto lt = arclength(left), rt = arclength(right);
        std::vector<double> grid = lt;
        grid.insert(grid.end(), rt.begin(), rt.end());
        std::sort(grid.begin(), grid.end());
        grid.erase(
            std::unique(grid.begin(), grid.end(), [](double a, double b) { return std::abs(a - b) < 1e-12; }),
            grid.end());
        std::map<std::pair<Index, Index>, std::vector<Index>> cuts;
        const auto refine = [&](const auto &path, const auto &t) {
            std::vector<Index> seam;
            for (double value : grid)
            {
                auto j = std::lower_bound(t.begin(), t.end(), value - 1e-12) - t.begin();
                if (std::abs(value - t[j]) <= 1e-12)
                {
                    seam.push_back(path[j]);
                    continue;
                }
                const auto a = path[j - 1], b = path[j];
                const double s = (value - t[j - 1]) / (t[j] - t[j - 1]);
                Point3 p{};
                for (int k = 0; k < 3; ++k)
                    p[k] = std::lerp(mesh.vertices[a][k], mesh.vertices[b][k], s);
                const Index v = static_cast<Index>(mesh.vertices.size());
                mesh.vertices.push_back(p);
                seam.push_back(v);
                cuts[{a, b}].push_back(v);
            }
            return seam;
        };
        const auto lhs = refine(left, lt), rhs = refine(right, rt);
        std::vector<Triangle> faces;
        for (const auto &t : mesh.triangles)
        {
            std::vector<Index> polygon;
            for (int k = 0; k < 3; ++k)
            {
                const Index a = t[k], b = t[(k + 1) % 3];
                polygon.push_back(a);
                if (auto it = cuts.find({a, b}); it != cuts.end())
                    polygon.insert(polygon.end(), it->second.begin(), it->second.end());
                else if (auto it = cuts.find({b, a}); it != cuts.end())
                    polygon.insert(polygon.end(), it->second.rbegin(), it->second.rend());
            }
            if (polygon.size() == 3)
            {
                faces.push_back(t);
                continue;
            }
            Point3 center{};
            for (auto v : t)
                for (int k = 0; k < 3; ++k)
                    center[k] += mesh.vertices[v][k] / 3;
            const Index c = static_cast<Index>(mesh.vertices.size());
            mesh.vertices.push_back(center);
            for (std::size_t i = 0; i < polygon.size(); ++i)
                faces.push_back({polygon[i], polygon[(i + 1) % polygon.size()], c});
        }
        const auto count = options.periods;
        if (mesh.vertices.size() > std::numeric_limits<Index>::max() / count)
            throw std::length_error("Rotation mesh too large");
        std::vector<Index> owner(mesh.vertices.size(), -1);
        for (std::size_t i = 0; i < rhs.size(); ++i)
            owner[rhs[i]] = lhs[i];
        SymmetricMesh result{{}, {count, {}}};
        std::vector<std::vector<Index>> indices(mesh.vertices.size(), std::vector<Index>(count));
        for (Index i = 0; std::size_t(i) < indices.size(); ++i)
        {
            if (owner[i] >= 0 && owner[i] != i)
                continue;
            const auto p = mesh.vertices[i];
            for (std::size_t j = 0; j < count; ++j)
            {
                if (j && owner[i] == i)
                {
                    indices[i][j] = indices[i][0];
                    continue;
                }
                const double angle = 2 * std::numbers::pi * j / count;
                indices[i][j] = static_cast<Index>(result.mesh.vertices.size());
                result.mesh.vertices.push_back(
                    owner[i] == i ? Point3{0, 0, p[2]}
                                  : Point3{p[0] * std::cos(angle) - p[1] * std::sin(angle),
                                           p[0] * std::sin(angle) + p[1] * std::cos(angle), p[2]});
            }
            result.correspondence.control_point_indices.insert(
                result.correspondence.control_point_indices.end(), indices[i].begin(), indices[i].end());
        }
        for (std::size_t i = 1; i + 1 < rhs.size(); ++i)
            for (std::size_t j = 0; j < count; ++j)
                indices[rhs[i]][j] = indices[lhs[i]][(j + 1) % count];
        for (std::size_t j = 0; j < count; ++j)
            for (const auto &t : faces)
                result.mesh.triangles.push_back({indices[t[0]][j], indices[t[1]][j], indices[t[2]][j]});
        return result;
    }

    SymmetricMesh SurfaceSymmetry::rotational(const SurfaceSnapshot &source,
                                              const SymmetryRotationalOptions &options) const
    {
        const auto &mesh = source.control_mesh;
        // A nonconvex lobe can cross a radial cut several times. Rotate the
        // cutting planes within one period to find a connected fundamental disk.
        const auto rotate = [](Point3 p, double angle) {
            return Point3{p[0] * std::cos(angle) - p[1] * std::sin(angle),
                          p[0] * std::sin(angle) + p[1] * std::cos(angle), p[2]};
        };
        if (options.periods < 2)
            throw std::invalid_argument("Rotation requires at least two periods");
        std::vector<Point3> points(mesh.vertices.size());
        constexpr int attempts = 32;
        for (int i = 0; i < attempts; ++i)
        {
            const double angle = 2 * std::numbers::pi * i / (attempts * double(options.periods));
            std::transform(mesh.vertices.begin(), mesh.vertices.end(), points.begin(),
                           [&](const auto &p) { return rotate(p, -angle); });
            try
            {
                auto result =
                    rotate_and_stitch(extract_rotation_sector({points, mesh.triangles}, options), options);
                const HalfEdgeMesh topology(result.mesh.vertices.size(), result.mesh.triangles);
                if (!topology.boundary_loops().empty() ||
                    result.mesh.triangles.size() != 2 * result.mesh.vertices.size() - 4)
                    throw NumericalError("Rotation sector is not a topological disk");
                for (auto &p : result.mesh.vertices)
                    p = rotate(p, angle);
                return result;
            }
            catch (const NumericalError &)
            {
                if (i + 1 == attempts)
                    throw;
            }
        }
        throw NumericalError("Cannot find a connected rotation sector");
    }
} // namespace cpgeo::detail
