#include "mesh_fixture.h"
#include "utils/mesh_quality.h"
#include "utils/triangulation.h"

#include <limits>

using namespace fixture;

/// Sums the shared face and unique adjacency terms over an independently traversed mesh.
/// @param[in] p_vertices Physical vertex positions.
/// @param[in] p_topology Mesh connectivity used to enumerate faces and unique interior edges.
/// @param[in] p_options Shared soft quality targets.
/// @return Whole-mesh objective with each face and each adjacency counted once.
static double whole_mesh_cost(const std::span<const Point3> p_vertices,
                               const HalfEdgeMesh &p_topology, const MeshQualityOptions &p_options)
{
    double cost = 0.;
    for (const auto &triangle : p_topology.triangles())
        cost += utils::triangle_quality_cost(p_vertices, triangle, p_options);
    for (Index edge = 0; edge < static_cast<Index>(3 * p_topology.triangles().size()); ++edge)
    {
        const Index opposite = p_topology.twin(edge);
        if (opposite > edge)
            cost += utils::normal_difference_cost(p_vertices, p_topology.triangles()[edge / 3],
                                                   p_topology.triangles()[opposite / 3], p_options);
    }
    return cost;
}

/// Checks analytic angles, scale invariance, finite soft folds and complete flip-energy descent.
int main()
{
    const std::array<Point3, 6> vertices{{{0., 0., 0.}, {1., 0., 0.},
        {.5, std::sqrt(3.) / 2., 0.}, {.5, 0., std::sqrt(3.) / 2.},
        {2., 0., 0.}, {0., 1., 0.}}};
    const Triangle equilateral{0, 1, 2}, right_triangle{0, 4, 5}, folded{0, 2, 1}, perpendicular{0, 1, 3};
    CHECK(std::abs(utils::triangle_minimum_angle(vertices, equilateral) - std::numbers::pi / 3.) < 1e-14);
    CHECK(std::abs(utils::triangle_quality_cost(vertices, equilateral) - 1.) < 1e-14);
    const double smallest_angle = std::atan(.5);
    CHECK(std::abs(utils::triangle_minimum_angle(vertices, right_triangle) - smallest_angle) < 1e-14);
    CHECK(std::abs(utils::triangle_quality_cost(vertices, right_triangle) -
                   std::pow((std::numbers::pi / 3.) / smallest_angle, 2)) < 1e-13);
    CHECK(utils::normal_difference_cost(vertices, equilateral, equilateral) < 1e-14);
    CHECK(std::abs(utils::normal_difference_cost(vertices, equilateral, perpendicular) - 1.) < 1e-14);
    CHECK(std::isfinite(utils::normal_difference_cost(vertices, equilateral, folded)));
    CHECK(utils::normal_difference_cost(vertices, equilateral, folded) > 2.);
    CHECK(std::isfinite(utils::triangle_quality_cost(vertices, right_triangle,
                                                     {.m_minimum_angle = 59. * std::numbers::pi / 180.})));
    CHECK(std::isinf(utils::triangle_quality_cost(vertices, {0, 1, 4})));

    const MeshQualityOptions balanced{.m_minimum_angle = 0., .m_balance_slivers = true};
    CHECK(utils::triangle_quality_cost(vertices, right_triangle, balanced) ==
          utils::triangle_quality_cost(vertices, right_triangle));
    CHECK(std::isinf(utils::triangle_quality_cost(vertices, {0, 1, 4}, balanced)));
    auto thin = vertices;
    thin[5][1] = .01;
    const double narrow_cost = utils::triangle_quality_cost(thin, right_triangle, balanced);
    thin[5][1] = .0001;
    const double thinner_cost = utils::triangle_quality_cost(thin, right_triangle, balanced);
    CHECK(36. < narrow_cost && narrow_cost < thinner_cost && thinner_cost < 108.);
    CHECK(thinner_cost < utils::normal_difference_cost(vertices, equilateral, folded, balanced));

    auto scaled_vertices = vertices;
    for (auto &point : scaled_vertices)
        for (auto &component : point)
            component *= 1000.;
    const MeshQualityOptions options{.m_target_edge_length = .5};
    auto scaled_options = options;
    scaled_options.m_target_edge_length *= 1000.;
    CHECK(std::abs(utils::triangle_quality_cost(vertices, right_triangle, options) -
                   utils::triangle_quality_cost(scaled_vertices, right_triangle, scaled_options)) < 1e-12);
    CHECK(utils::triangle_quality_cost(vertices, right_triangle, options) >
          utils::triangle_quality_cost(vertices, right_triangle));

    const auto mesh = waisted_mesh(5, 13);
    auto topology = mesh.m_topology;
    const MeshQualityOptions mesh_options{.m_target_edge_length = .6};
    for (std::size_t pass = 0; pass < 5; ++pass)
    {
        const double before = whole_mesh_cost(mesh.m_vertices, topology, mesh_options);
        auto candidate = topology;
        utils::optimize_edge_flips(mesh.m_vertices, candidate, 1, {}, 0, mesh_options);
        CHECK(whole_mesh_cost(mesh.m_vertices, candidate, mesh_options) <= before + 1e-10);
        CHECK(candidate.boundary_loops().empty());
        topology = std::move(candidate);
    }
    const std::array<Point3, 4> quad{{{0., 0., 0.}, {2., 0., 0.}, {2., 1., 0.}, {0., 2., 0.}}};
    const HalfEdgeMesh initial(quad.size(), {{0, 1, 3}, {1, 2, 3}});
    auto improved = initial;
    utils::optimize_edge_flips(quad, improved, 10);
    CHECK(!std::ranges::equal(initial.triangles(), improved.triangles()));
    CHECK(whole_mesh_cost(quad, improved, {}) < whole_mesh_cost(quad, initial, {}));
    CHECK(initial.boundary_loops() == improved.boundary_loops());
}
