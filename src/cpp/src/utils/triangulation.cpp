#include "utils/triangulation.h"
#include "utils/chart_derivatives.h"
#include "types/numerical_error.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>

namespace cpgeo::utils
{
    // Signed double area and in-circle predicates use extended precision for clustered sites.
    static long double area(const Point2 a, const Point2 b, const Point2 c)
    {
        return (static_cast<long double>(b[0]) - a[0]) * (c[1] - a[1]) -
               (static_cast<long double>(b[1]) - a[1]) * (c[0] - a[0]);
    }

    static bool inside_circle(Point2 a, const Point2 b, const Point2 c, Point2 p)
    {
        // Translate to a triangle corner for distant insertions. Subtracting
        // three almost identical lifted rows loses the small cavity determinant.
        const auto distance2 = [](Point2 u, Point2 v) {
            const double x = u[0] - v[0], y = u[1] - v[1];
            return x * x + y * y;
        };
        const bool swap_origin = distance2(a, p) > 4 * (distance2(a, b) + distance2(a, c));
        if (swap_origin)
            std::swap(a, p);
        const long double ax = static_cast<long double>(a[0]) - p[0],
                          ay = static_cast<long double>(a[1]) - p[1];
        const long double bx = static_cast<long double>(b[0]) - p[0],
                          by = static_cast<long double>(b[1]) - p[1];
        const long double cx = static_cast<long double>(c[0]) - p[0],
                          cy = static_cast<long double>(c[1]) - p[1];
        const long double det = (ax * ax + ay * ay) * (bx * cy - by * cx) +
                                (bx * bx + by * by) * (cx * ay - cy * ax) +
                                (cx * cx + cy * cy) * (ax * by - ay * bx);
        return swap_origin ? det <= 0 : det >= 0;
    }

    std::vector<Triangle> triangulate_delaunay(const std::span<const Point2> input)
    {
        if (input.size() < 3 || input.size() > std::numeric_limits<Index>::max() - 3)
            throw std::invalid_argument("Invalid planar site count");
        double scale = 0;
        std::set<Point2> distinct;
        for (const auto &p : input)
        {
            if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !distinct.insert(p).second)
                throw std::invalid_argument("Expected distinct finite planar sites");
            scale = std::max({scale, std::abs(p[0]), std::abs(p[1])});
        }
        std::vector<Point2> sites(input.begin(), input.end());
        for (auto &p : sites)
            for (auto &x : p)
                x /= scale;
        const Index n = static_cast<Index>(sites.size());
        sites.insert(sites.end(), {{-1e8, -1e8}, {1e8, -1e8}, {0, 1e8}});
        std::vector<Triangle> faces{{n, n + 1, n + 2}};
        for (Index i = 0; i < n; ++i)
        {
            std::map<std::pair<Index, Index>, int> boundary;
            std::erase_if(faces, [&](const Triangle &t) {
                if (!inside_circle(sites[t[0]], sites[t[1]], sites[t[2]], sites[i]))
                    return false;
                for (int k = 0; k < 3; ++k)
                    ++boundary[std::minmax(t[k], t[(k + 1) % 3])];
                return true;
            });
            for (const auto &[edge, count] : boundary)
            {
                if (count != 1)
                    continue;
                auto [a, b] = edge;
                const auto sign = area(sites[a], sites[b], sites[i]);
                if (sign == 0)
                    continue;
                if (sign < 0)
                    std::swap(a, b);
                faces.push_back({a, b, i});
            }
        }
        std::erase_if(faces, [n](const Triangle &t) { return *std::max_element(t.begin(), t.end()) >= n; });
        if (faces.empty())
            throw std::invalid_argument("Collinear planar sites");
        return faces;
    }

    static double determinant(const Point3 &a, const Point3 &b, const Point3 &c)
    {
        double det = 0;
        for (int k = 0; k < 3; ++k)
        {
            const int i = (k + 1) % 3, j = (k + 2) % 3;
            det += a[k] * ((b[i] - a[i]) * (c[j] - a[j]) - (b[j] - a[j]) * (c[i] - a[i]));
        }
        return det;
    }

    std::vector<Triangle> triangulate_unit_sphere(const std::span<const Point3> points)
    {
        if (points.size() < 4)
            throw std::invalid_argument("A spherical mesh needs four sites");
        for (const auto &p : points)
            validate_query(p, EvaluationOrder::position);
        // Project from an actual site. Its incident triangles are exactly the planar hull fan.
        const auto pole = points.back();
        const int axis = std::min_element(pole.begin(), pole.end(),
                                          [](double a, double b) { return std::abs(a) < std::abs(b); }) -
                         pole.begin();
        Point3 x{};
        x[(axis + 1) % 3] = -pole[(axis + 2) % 3];
        x[(axis + 2) % 3] = pole[(axis + 1) % 3];
        const double length = std::hypot(x[0], x[1], x[2]);
        for (auto &d : x)
            d /= length;
        std::vector<Point2> uv;
        for (const auto &p : points.first(points.size() - 1))
        {
            double squared = 0;
            for (int k = 0; k < 3; ++k)
                squared += (p[k] - pole[k]) * (p[k] - pole[k]);
            if (squared == 0)
                throw std::invalid_argument("Duplicate reference site");
            uv.push_back({std::inner_product(p.begin(), p.end(), x.begin(), 0.) / squared,
                          determinant(p, pole, x) / squared});
        }
        auto faces = triangulate_delaunay(uv);
        const HalfEdgeMesh disk(uv.size(), faces);
        const auto loops = disk.boundary_loops();
        if (loops.size() != 1)
            throw NumericalError("Invalid stereographic hull");
        const auto &loop = loops.front();
        for (std::size_t j = 0; j < loop.size(); ++j)
            faces.push_back({loop[j], loop[(j + 1) % loop.size()], static_cast<Index>(uv.size())});
        for (auto &t : faces)
        {
            const auto sign = determinant(points[t[0]], points[t[1]], points[t[2]]);
            if (sign == 0)
                throw NumericalError("Degenerate spherical face");
            if (sign < 0)
                std::swap(t[0], t[1]);
        }
        const HalfEdgeMesh closed(points.size(), faces);
        if (!closed.boundary_loops().empty() || faces.size() != 2 * points.size() - 4)
            throw NumericalError("Reference sites do not triangulate the sphere");
        return faces;
    }

    // Negative largest angle, in radians, increases with triangle quality.
    static double quality(const Point3 &a, const Point3 &b, const Point3 &c)
    {
        const auto length = [](const Point3 &p, const Point3 &q) {
            return std::hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
        };
        std::array<double, 3> sides{length(a, b), length(b, c), length(c, a)};
        std::sort(sides.begin(), sides.end());
        if (sides[0] * sides[1] < 1e-12)
            return -std::acos(-1.);
        return -std::acos(std::clamp((sides[0] * sides[0] + sides[1] * sides[1] - sides[2] * sides[2]) /
                                         (2 * sides[0] * sides[1]),
                                     -1., 1.));
    }

    static Point3 normal(const Point3 &a, const Point3 &b, const Point3 &c)
    {
        Point3 result{};
        for (int k = 0; k < 3; ++k)
        {
            const int i = (k + 1) % 3, j = (k + 2) % 3;
            result[k] = (b[i] - a[i]) * (c[j] - a[j]) - (b[j] - a[j]) * (c[i] - a[i]);
        }
        const auto norm = std::hypot(result[0], result[1], result[2]);
        if (norm > 0)
            for (auto &x : result)
                x /= norm;
        return result;
    }

    HalfEdgeMesh optimize_edge_flips(const std::span<const Point3> p, HalfEdgeMesh mesh,
                                     const std::size_t limit, const std::span<const Point3> ref,
                                     const std::size_t fixed)
    {
        if (p.size() != mesh.vertex_count() || (!ref.empty() && p.size() != ref.size()))
            throw std::invalid_argument("Edge flip geometry size mismatch");
        for (std::size_t pass = 0; pass < limit; ++pass)
        {
            bool changed = false;
            for (Index e = 0; e < static_cast<Index>(3 * mesh.triangles().size()); ++e)
            {
                const Index opposite = mesh.twin(e);
                if (opposite < e)
                    continue;
                const Index a = mesh.origin(e), b = mesh.origin(opposite);
                if (std::size_t(a) < fixed && std::size_t(b) < fixed)
                    continue;
                const Index c = mesh.origin(mesh.next(mesh.next(e))),
                            d = mesh.origin(mesh.next(mesh.next(opposite)));
                if (!ref.empty() && (determinant(ref[c], ref[d], ref[b]) <= 1e-14 ||
                                     determinant(ref[d], ref[c], ref[a]) <= 1e-14))
                    continue;
                const auto old_a = normal(p[a], p[b], p[c]), old_b = normal(p[b], p[a], p[d]);
                const auto new_b = normal(p[c], p[d], p[b]), new_a = normal(p[d], p[c], p[a]);
                if (std::inner_product(new_a.begin(), new_a.end(), new_b.begin(), 0.) < .2)
                    continue;
                const auto compatible = [&](Index edge, const Point3 &before, const Point3 &after) {
                    const auto twin = mesh.twin(edge);
                    if (twin < 0)
                        return true;
                    const auto &t = mesh.triangles()[twin / 3];
                    const auto adjoining = normal(p[t[0]], p[t[1]], p[t[2]]);
                    const auto previous =
                        std::inner_product(before.begin(), before.end(), adjoining.begin(), 0.);
                    const auto next = std::inner_product(after.begin(), after.end(), adjoining.begin(), 0.);
                    return next >= .2 && next >= previous - .05;
                };
                if (!compatible(mesh.next(e), old_a, new_b) ||
                    !compatible(mesh.next(mesh.next(e)), old_a, new_a) ||
                    !compatible(mesh.next(opposite), old_b, new_a) ||
                    !compatible(mesh.next(mesh.next(opposite)), old_b, new_b))
                    continue;
                if (std::min(quality(p[c], p[d], p[b]), quality(p[d], p[c], p[a])) >
                    std::min(quality(p[a], p[b], p[c]), quality(p[b], p[a], p[d])) + 1e-6)
                    changed |= mesh.flip_edge(e);
            }
            if (!changed)
                break;
        }
        return mesh;
    }
} // namespace cpgeo::utils
