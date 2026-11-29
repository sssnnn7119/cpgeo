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
    /// @param[in] p_nodes Reference knots in control order.
    /// @param[in] p_radii Per-control support radii.
    /// @param[in] p_queries Sphere directions, including cell faces and support boundaries.
    void check_queries(const std::vector<Point3> &p_nodes, const std::vector<double> &p_radii,
                       const std::vector<Point3> &p_queries)
    {
        const detail::SupportIndex index(p_nodes, p_radii);
        for (const auto &query_point : p_queries) {
            std::vector<Index> expected;
            for (std::size_t node_index = 0; node_index < p_nodes.size(); ++node_index) {
                const auto &reference_node = p_nodes[node_index];
                if (std::hypot(reference_node[0] - query_point[0], reference_node[1] - query_point[1],
                               reference_node[2] - query_point[2]) < p_radii[node_index])
                    expected.push_back(static_cast<Index>(node_index));
            }
            CHECK(index.candidates(query_point) == expected);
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
    for (int node_index = 0; node_index < 1000; ++node_index) {
        Point3 reference_node{normal(generator), normal(generator), normal(generator)};
        const double norm = std::hypot(reference_node[0], reference_node[1], reference_node[2]);
        for (auto &coordinate : reference_node)
            coordinate /= norm;
        queries.push_back(reference_node);
        if (node_index % 4 == 0)
            reference_node = {0, 0, 1};
        nodes.push_back(reference_node);
        const double distance = std::hypot(reference_node[0], reference_node[1], reference_node[2] - 1);
        switch (node_index % 6) {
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
