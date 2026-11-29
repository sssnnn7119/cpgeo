#include "detail/support_index.h"
#include "check.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <random>

namespace
{
    using namespace cpgeo;

    /// Compares support membership and ordering with an independent strict chord-distance scan.
    /// @param[in] nodes Reference knots in control order.
    /// @param[in] radii Per-control support radii.
    /// @param[in] queries Sphere directions, including cell faces and support boundaries.
    void check_queries(const std::vector<Point3> &nodes, const std::vector<double> &radii,
                       const std::vector<Point3> &queries)
    {
        const detail::SupportIndex index(nodes, radii);
        for (const auto &q : queries) {
            std::vector<Index> expected;
            for (std::size_t i = 0; i < nodes.size(); ++i) {
                const auto &p = nodes[i];
                if (std::hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]) < radii[i])
                    expected.push_back(static_cast<Index>(i));
            }
            CHECK(index.candidates(q) == expected);
        }
    }
} // namespace

/// Verifies octant ties, near-tangent balls, dense clusters, broad supports, and empty leaves.
/// @return Zero when all accelerated queries match the dense scan.
int main()
{
    using namespace cpgeo;
    std::mt19937 generator(734);
    std::normal_distribution<double> normal;
    std::vector<Point3> queries{{0, 0, 1}, {0, 0, -1}, {0, 1, 0}, {0, -1, 0}, {1, 0, 0}, {-1, 0, 0}};
    std::vector<Point3> nodes;
    std::vector<double> radii;
    for (int i = 0; i < 1000; ++i) {
        Point3 p{normal(generator), normal(generator), normal(generator)};
        const double norm = std::hypot(p[0], p[1], p[2]);
        for (auto &x : p)
            x /= norm;
        queries.push_back(p);
        if (i % 4 == 0)
            p = {0, 0, 1};
        nodes.push_back(p);
        const double distance = std::hypot(p[0], p[1], p[2] - 1);
        switch (i % 6) {
        case 0:
            radii.push_back(distance);
            break;
        case 1:
            radii.push_back(std::nextafter(distance, 2.1));
            break;
        case 2:
            radii.push_back(std::nextafter(distance, 0.));
            break;
        case 3:
            radii.push_back(2.);
            break;
        default:
            radii.push_back(0.03);
        }
    }
    check_queries(nodes, radii, queries);
    std::fill(radii.begin(), radii.end(), 0.04);
    check_queries(nodes, radii, queries);
    const double tiny = std::numeric_limits<double>::denorm_min();
    check_queries({{0, 0, 1}, {tiny, 0, 1}}, {tiny, tiny}, {{0, 0, 1}, {tiny, 0, 1}});
    check_queries({}, {}, queries);
}
