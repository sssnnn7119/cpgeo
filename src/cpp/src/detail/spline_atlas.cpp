#include "detail/spline_atlas.h"
#include "types/cubic_basis.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <numeric>

namespace cpgeo::detail
{
    static double dot(const Point3 &a, const Point3 &b)
    {
        return std::inner_product(a.begin(), a.end(), b.begin(), 0.);
    }
    static Point3 unit(Point3 p)
    {
        const auto length = std::sqrt(dot(p, p));
        for (auto &x : p)
            x /= length;
        return p;
    }

    std::optional<AxialChart> select_axial_chart(const SurfaceSnapshot &geometry)
    {
        std::array<Point3, 3> moment{};
        for (const auto &p : geometry.reference_nodes)
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    moment[i][j] += p[i] * p[j] / geometry.reference_nodes.size();
        int axis = 0;
        for (int i = 1; i < 3; ++i)
            if (moment[i][i] > moment[axis][axis])
                axis = i;
        Point3 direction{};
        direction[axis] = 1;
        for (int i = 0; i < 32; ++i)
            direction = unit({dot(moment[0], direction), dot(moment[1], direction), dot(moment[2], direction)});
        if (dot(direction, {dot(moment[0], direction), dot(moment[1], direction), dot(moment[2], direction)}) <
            .68)
            return {};
        std::array<Point3, 2> poles{};
        std::array<double, 2> radii{};
        for (int side = 0; side < 2; ++side)
        {
            std::vector<double> scales;
            for (std::size_t i = 0; i < geometry.reference_nodes.size(); ++i)
                if ((dot(direction, geometry.reference_nodes[i]) < 0) == bool(side))
                    scales.push_back(geometry.thresholds[i]);
            if (scales.empty())
                return {};
            std::sort(scales.begin(), scales.end());
            const auto smallest = scales.front();
            if (smallest <= 0 || scales[std::size_t(.9 * (scales.size() - 1))] < 16 * smallest)
                return {};
            for (std::size_t i = 0; i < geometry.reference_nodes.size(); ++i)
            {
                const auto p = geometry.reference_nodes[i];
                if ((dot(direction, p) < 0) != bool(side))
                    continue;
                const double weight = std::pow(smallest / geometry.thresholds[i], 2);
                for (int k = 0; k < 3; ++k)
                    poles[side][k] += weight * p[k];
            }
            poles[side] = unit(poles[side]);
            radii[side] = std::min(.25, 2 * smallest);
        }
        const auto north = poles[0], south = poles[1];
        const double cosine = dot(north, south);
        if (cosine >= 0)
            return {};
        Point3 tangent = south;
        for (int i = 0; i < 3; ++i)
            tangent[i] -= cosine * north[i];
        if (dot(tangent, tangent) < 1e-24)
        {
            axis = std::min_element(north.begin(), north.end(),
                                    [](double a, double b) { return std::abs(a) < std::abs(b); }) -
                   north.begin();
            for (int i = 0; i < 3; ++i)
                tangent[i] = (i == axis) - north[i] * north[axis];
        }
        tangent = unit(tangent);
        Point3 bitangent{};
        for (int i = 0; i < 3; ++i)
            bitangent[i] =
                north[(i + 1) % 3] * tangent[(i + 2) % 3] - north[(i + 2) % 3] * tangent[(i + 1) % 3];
        return AxialChart{north, tangent, bitangent, dot(south, tangent) / (1 - cosine), radii[0], radii[1]};
    }

    Point3 to_cube(const Point3 &p, const std::optional<AxialChart> &chart)
    {
        if (!chart)
        {
            const auto scale = std::max({std::abs(p[0]), std::abs(p[1]), std::abs(p[2])});
            return {p[0] / scale, p[1] / scale, p[2] / scale};
        }
        const auto &f = *chart;
        using Complex = std::complex<double>;
        const Complex xy{dot(p, f.tangent), dot(p, f.bitangent)};
        const double z = dot(p, f.north);
        const Complex w = z >= 0 ? xy : Complex(1 - z);
        const Complex d = (z >= 0 ? Complex(1 + z) : std::conj(xy)) - f.inverse_pole * w;
        const auto wd = w * std::conj(d);
        const auto scale = std::max(std::abs(wd.real()), std::abs(wd.imag()));
        if (std::abs(d) > 0 && scale <= f.north_radius * std::norm(d))
        {
            const auto q = w / d / f.north_radius;
            return {q.real(), q.imag(), 1};
        }
        if (std::abs(w) > 0 && scale <= f.south_radius * std::norm(w))
        {
            const auto q = std::conj(d / w) / f.south_radius;
            return {q.real(), q.imag(), -1};
        }
        const auto q = w / d, ray = q / std::max(std::abs(q.real()), std::abs(q.imag()));
        const double lo = -std::log(f.south_radius * std::abs(ray)),
                     hi = std::log(f.north_radius * std::abs(ray));
        return {ray.real(), ray.imag(), 2 * (std::log(std::abs(q)) - lo) / (hi - lo) - 1};
    }

    Point3 from_cube(const Point3 &cube, const std::optional<AxialChart> &chart)
    {
        if (!chart)
            return unit(cube);
        const auto &f = *chart;
        using Complex = std::complex<double>;
        const Complex xy{cube[0], cube[1]};
        Complex w, d = 1.;
        if (cube[2] == 1)
            w = f.north_radius * xy;
        else if (cube[2] == -1)
        {
            w = 1.;
            d = f.south_radius * std::conj(xy);
        }
        else
        {
            const double r = std::abs(xy), t = (1 + cube[2]) / 2;
            w = std::exp(t * std::log(f.north_radius * r) - (1 - t) * std::log(f.south_radius * r)) * xy / r;
        }
        d += f.inverse_pole * w;
        const auto lateral = 2. * w * std::conj(d);
        Point3 p{};
        for (int k = 0; k < 3; ++k)
            p[k] = ((std::norm(d) - std::norm(w)) * f.north[k] + lateral.real() * f.tangent[k] +
                    lateral.imag() * f.bitangent[k]) /
                   (std::norm(d) + std::norm(w));
        return p;
    }

    std::array<int, 2> face_axes(Index face)
    {
        std::array<int, 2> axes{(face / 2 + 1) % 3, (face / 2 + 2) % 3};
        if (face % 2)
            std::swap(axes[0], axes[1]);
        return axes;
    }
    Point3 cube_site(Index face, double u, double v)
    {
        Point3 p{};
        const auto [a, b] = face_axes(face);
        p[face / 2] = face % 2 ? -1. : 1.;
        p[a] = 2 * u - 1;
        p[b] = 2 * v - 1;
        return p;
    }

    // Distinct breaks include each clamped endpoint once.
    static double knot(std::span<const double> breaks, int i)
    {
        return breaks[std::clamp(i - 3, 0, static_cast<int>(breaks.size()) - 1)];
    }
    std::vector<double> spline_sites(std::span<const double> breaks)
    {
        std::vector<double> sites(breaks.size() + 2);
        for (int i = 0; i < static_cast<int>(sites.size()); ++i)
            sites[i] = (knot(breaks, i + 1) + knot(breaks, i + 2) + knot(breaks, i + 3)) / 3.;
        return sites;
    }

    // Four nonzero Cox-de Boor basis functions and their first derivatives.
    static CubicBasis cubic(std::span<const double> breaks, double t)
    {
        const int first = std::clamp<int>(
            std::upper_bound(breaks.begin(), breaks.end(), t) - breaks.begin() - 1, 0, breaks.size() - 2);
        std::array<double, 4> value{1}, derivative{};
        for (int degree = 1; degree <= 3; ++degree)
        {
            double carry = 0, dc = 0;
            for (int j = 0; j < degree; ++j)
            {
                const auto start = knot(breaks, first + 4 + j - degree), end = knot(breaks, first + 4 + j);
                const auto ratio = value[j] / (end - start);
                value[j] = carry + (end - t) * ratio;
                carry = (t - start) * ratio;
                if (degree == 3)
                {
                    derivative[j] = dc - 3 * ratio;
                    dc = 3 * ratio;
                }
            }
            value[degree] = carry;
            derivative[degree] = dc;
        }
        return {first, value, derivative};
    }

    // Factor the collocation matrix once, then solve all coordinate lines of this axis.
    static std::vector<Point3> solve_axis(std::span<const double> breaks, std::vector<Point3> values,
                                          int stride, int lines)
    {
        const auto sites = spline_sites(breaks);
        const int n = static_cast<int>(sites.size());
        std::vector<std::array<double, 7>> band(n);
        for (int i = 0; i < n; ++i)
        {
            const auto [start, b, d] = cubic(breaks, sites[i]);
            for (int j = 0; j < 4; ++j)
                band[i][start + j - i + 3] = b[j];
        }
        for (int i = 0; i < n; ++i)
            for (int j = i + 1; j < std::min(i + 4, n); ++j)
            {
                auto &factor = band[j][i - j + 3];
                factor /= band[i][3];
                for (int k = i + 1; k < std::min(i + 4, n); ++k)
                    band[j][k - j + 3] -= factor * band[i][k - i + 3];
            }
        for (int l = 0; l < lines; ++l)
        {
            const int base = stride == 1 ? l * n : l;
            const auto row = [&](int i) -> Point3 & { return values[base + i * stride]; };
            for (int i = 0; i < n; ++i)
                for (int j = std::max(0, i - 3); j < i; ++j)
                    for (int k = 0; k < 3; ++k)
                        row(i)[k] -= band[i][j - i + 3] * row(j)[k];
            for (int i = n - 1; i >= 0; --i)
            {
                for (int j = i + 1; j < std::min(i + 4, n); ++j)
                    for (int k = 0; k < 3; ++k)
                        row(i)[k] -= band[i][j - i + 3] * row(j)[k];
                for (auto &x : row(i))
                    x /= band[i][3];
            }
        }
        return values;
    }

    std::vector<Point3> interpolate_grid(std::span<const double> u, std::span<const double> v,
                                         std::vector<Point3> samples)
    {
        const int nv = static_cast<int>(v.size() + 2);
        return solve_axis(v, solve_axis(u, std::move(samples), nv, nv), 1, static_cast<int>(u.size() + 2));
    }
    PatchEvaluation evaluate_patch(const SplinePatch &patch, double u, double v)
    {
        const auto [iu, bu, du] = cubic(patch.u_breaks, u);
        const auto [iv, bv, dv] = cubic(patch.v_breaks, v);
        const auto nv = patch.v_breaks.size() + 2;
        PatchEvaluation result{};
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
            {
                const auto &pole = patch.poles[(iu + i) * nv + iv + j];
                for (int k = 0; k < 3; ++k)
                {
                    result.position[k] += bu[i] * bv[j] * pole[k];
                    result.tangent_u[k] += du[i] * bv[j] * pole[k];
                    result.tangent_v[k] += bu[i] * dv[j] * pole[k];
                }
            }
        return result;
    }
} // namespace cpgeo::detail
