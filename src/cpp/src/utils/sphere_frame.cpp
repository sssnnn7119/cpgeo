#include "utils/sphere_frame.h"
#include "utils/chart_derivatives.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace cpgeo::utils
{
    /// Normalizes a nonzero chart axis.
    /// @param[in] v Nonzero axis in reference space.
    /// @return Unit direction.
    static Point3 unit_vector(Point3 v)
    {
        const double norm = std::hypot(v[0], v[1], v[2]);
        for (auto &x : v)
            x /= norm;
        return v;
    }

    SphereFrame choose_patch_frame(const std::span<const Point3> vertices)
    {
        Point3 opposite_center{}, pole{};
        for (const auto &p : vertices)
            for (int k = 0; k < 3; ++k)
                opposite_center[k] -= p[k];
        double best = -1;
        const auto consider = [&](const Point3 &axis) {
            if (std::hypot(axis[0], axis[1], axis[2]) < 1e-12)
                return;
            const auto candidate = unit_vector(axis);
            double margin = 2;
            for (const auto &p : vertices)
                margin = std::min(margin, 1. - std::inner_product(p.begin(), p.end(), candidate.begin(), 0.));
            if (margin > best) {
                pole = candidate;
                best = margin;
            }
        };
        consider(opposite_center);
        for (int k = 0; k < 3; ++k) {
            Point3 axis{};
            axis[k] = 1;
            consider(axis);
            axis[k] = -1;
            consider(axis);
        }
        consider({1, 1, 1});
        const auto least = std::min_element(pole.begin(), pole.end(),
                                            [](double a, double b) { return std::abs(a) < std::abs(b); });
        const auto k = std::size_t(least - pole.begin());
        Point3 transverse{};
        transverse[(k + 1) % 3] = -pole[(k + 2) % 3];
        transverse[(k + 2) % 3] = pole[(k + 1) % 3];
        const auto tangent = unit_vector(transverse);
        return {tangent,
                {pole[1] * tangent[2] - pole[2] * tangent[1], pole[2] * tangent[0] - pole[0] * tangent[2],
                 pole[0] * tangent[1] - pole[1] * tangent[0]},
                pole};
    }

    Point2 project_to_chart(const Point3 &point, const SphereFrame &frame)
    {
        validate_query(point, EvaluationOrder::position);
        const double distance =
            std::hypot(point[0] - frame.pole[0], point[1] - frame.pole[1], point[2] - frame.pole[2]);
        if (distance == 0)
            throw std::invalid_argument("Chart pole has no finite UV coordinates");
        return {4 * (std::inner_product(point.begin(), point.end(), frame.tangent.begin(), 0.) / distance) /
                    distance,
                4 * (std::inner_product(point.begin(), point.end(), frame.bitangent.begin(), 0.) / distance) /
                    distance};
    }

    Point3 lift_from_chart(const Point2 &uv, const SphereFrame &frame)
    {
        if (!std::isfinite(uv[0]) || !std::isfinite(uv[1]))
            throw std::invalid_argument("Expected finite UV coordinates");
        const double scale = std::max({2., std::abs(uv[0]), std::abs(uv[1])});
        const double u = uv[0] / scale, v = uv[1] / scale, h = 2 / scale;
        const double denom = u * u + v * v + h * h;
        const Point3 local{2 * h * u / denom, 2 * h * v / denom, 1 - 2 * h * h / denom};
        Point3 point{};
        for (int k = 0; k < 3; ++k)
            point[k] = local[0] * frame.tangent[k] + local[1] * frame.bitangent[k] + local[2] * frame.pole[k];
        return point;
    }
} // namespace cpgeo::utils
