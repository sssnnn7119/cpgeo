#include "mesh_fixture.h"
#include "detail/face_index.h"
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

/// Checks that trial faces are scored on the mapped surface and across their boundary.
static void check_patch_quality()
{
    const std::array<Point3, 6> points{{{-1., 0., 0.}, {1., 0., 0.}, {0., 1., 0.},
                                        {0., -1., 0.}, {0., 0., 0.}, {0., .99, 0.}}};
    const std::array<Triangle, 2> original{{{0, 1, 2}, {1, 0, 3}}};
    const MeshQualityOptions quality{.m_target_edge_length = 1.};
    const auto split_cost = [&](const Index p_midpoint) {
        const std::array<Triangle, 4> split{{{0, p_midpoint, 2}, {p_midpoint, 1, 2},
                                             {1, p_midpoint, 3}, {p_midpoint, 0, 3}}};
        return utils::patch_quality_cost(points, split, {}, {}, quality);
    };
    const double initial = utils::patch_quality_cost(points, original, {}, {}, quality);
    CHECK(split_cost(4) < initial);
    CHECK(split_cost(5) > initial);

    // Compare the same edge as an internal and an external adjacency. Use a
    // right angle so that the face costs remain resolvable alongside the bend.
    auto bent_points = points;
    bent_points[5] = {0., 0., 1.};
    const std::array<Triangle, 2> bent{{{0, 1, 2}, {1, 0, 5}}};
    const double face_cost = utils::triangle_quality_cost(bent_points, bent[0], quality);
    const double pair_cost = utils::patch_quality_cost(bent_points, bent, {}, {}, quality);
    const double boundary_cost = utils::patch_quality_cost(bent_points, std::span(bent).first(1), bent,
                                                            {{{0, 1}, 1}}, quality);
    CHECK(std::abs(pair_cost - (face_cost + .5)) < 1e-12);
    CHECK(std::abs(boundary_cost - (face_cost + 1.)) < 1e-12);

    // At a full fold the singular normal term dominates both face terms.
    const double folded_cost = utils::patch_quality_cost(points, bent, {}, {}, quality);
    const double folded_boundary = utils::patch_quality_cost(points, std::span(bent).first(1), bent,
                                                             {{{0, 1}, 1}}, quality);
    CHECK(std::isfinite(folded_cost) && std::abs(2. * folded_cost / folded_boundary - 1.) < 1e-12);
}

/// Checks collisions with both retained and newly accepted triangles in one batch.
static void check_pending_faces()
{
    const std::array<Point3, 6> points{{{0., 0., 0.}, {1., 0., 0.}, {0., 1., 0.},
                                        {.2, .2, -1.}, {.2, .2, 1.}, {.4, .2, 1.}}};
    const HalfEdgeMesh topology(points.size(), {{0, 1, 2}});
    detail::FaceIndex index(points, topology);
    const std::array<Triangle, 1> crossing{{{3, 4, 5}}};
    const std::array<Index, 1> removed{0};
    CHECK(index.intersects(points, {}, crossing));
    CHECK(!index.intersects(points, removed, crossing));
    index.replace(points, removed, crossing);
    CHECK(index.intersects(points, {}, topology.triangles()));
}

/// Checks analytic angles, scale invariance, finite soft folds and complete flip-energy descent.
int main()
{
    check_patch_quality();
    check_pending_faces();
    const std::array<Point3, 6> vertices{{{0., 0., 0.}, {1., 0., 0.},
        {.5, std::sqrt(3.) / 2., 0.}, {.5, 0., std::sqrt(3.) / 2.},
        {2., 0., 0.}, {0., 1., 0.}}};
    const Triangle equilateral{0, 1, 2}, right_triangle{0, 4, 5}, folded{0, 2, 1}, perpendicular{0, 1, 3};
    CHECK(std::abs(utils::triangle_minimum_angle(vertices, equilateral) - std::numbers::pi / 3.) < 1e-14);
    CHECK(utils::triangle_quality_cost(vertices, equilateral) < 1e-28);
    const double smallest_angle = std::atan(.5);
    CHECK(std::abs(utils::triangle_minimum_angle(vertices, right_triangle) - smallest_angle) < 1e-14);
    const double mean_ratio = 4. * std::numbers::sqrt3 / 10.;
    const double right_cost = std::pow(1. / mean_ratio - 1., 2);
    CHECK(std::abs(utils::triangle_quality_cost(vertices, right_triangle) - right_cost) < 1e-13);
    CHECK(std::abs(utils::triangle_quality_cost(vertices, {4, 5, 0}) - right_cost) < 1e-13);
    CHECK(std::abs(utils::triangle_quality_cost(vertices, {5, 4, 0}) - right_cost) < 1e-13);
    CHECK(utils::normal_difference_cost(vertices, equilateral, equilateral) < 1e-14);
    CHECK(std::abs(utils::normal_difference_cost(vertices, equilateral, perpendicular) - 1.) < 1e-14);
    CHECK(std::isfinite(utils::normal_difference_cost(vertices, equilateral, folded)));
    CHECK(utils::normal_difference_cost(vertices, equilateral, folded) > 2.);
    const double target = std::numbers::pi / 4.;
    const double expected_penalty = std::pow(1. - smallest_angle / target, 2);
    CHECK(std::abs(utils::triangle_quality_cost(vertices, right_triangle, {.m_minimum_angle = target}) -
                   right_cost - expected_penalty) < 1e-13);
    const Triangle isosceles{0, 1, 5};
    const double raised_target = 50. * std::numbers::pi / 180.;
    CHECK(std::abs(utils::triangle_quality_cost(vertices, isosceles, {.m_minimum_angle = raised_target}) -
                   utils::triangle_quality_cost(vertices, isosceles) - 2. * .1 * .1) < 1e-13);
    CHECK(std::abs(utils::triangle_quality_cost(vertices, isosceles) -
                   std::pow(2. / std::numbers::sqrt3 - 1., 2)) < 1e-13);

    // Small bends stay inexpensive. Beyond a right angle the penalty rises rapidly.
    auto bent = vertices;
    const auto bend_cost = [&](const double p_degrees, const MeshQualityOptions &p_options = {}) {
        const double radians = p_degrees * std::numbers::pi / 180.;
        bent[3] = {0., std::cos(radians), std::sin(radians)};
        return utils::normal_difference_cost(bent, equilateral, perpendicular, p_options);
    };
    CHECK(bend_cost(0.) < 1e-28);
    CHECK(bend_cost(30.) < .01);
    CHECK(std::abs(bend_cost(120.) - 9.) < 1e-12);
    CHECK(std::abs(bend_cost(150.) - std::pow(std::tan(75. * std::numbers::pi / 180.), 4)) < 1e-10);
    CHECK(std::abs(bend_cost(120., {.m_normal_cosine = 0.}) - bend_cost(120.) - .25) < 1e-12);
    CHECK(std::isinf(utils::triangle_quality_cost(vertices, {0, 1, 4})));

    const MeshQualityOptions balanced{};
    CHECK(balanced.m_minimum_angle == 0. && balanced.m_normal_cosine == -1.);
    CHECK(utils::triangle_quality_cost(vertices, right_triangle, balanced) ==
          utils::triangle_quality_cost(vertices, right_triangle));
    CHECK(std::isinf(utils::triangle_quality_cost(vertices, {0, 1, 4}, balanced)));
    auto thin = vertices;
    thin[5][1] = .01;
    const double narrow_cost = utils::triangle_quality_cost(thin, right_triangle, balanced);
    thin[5][1] = .0001;
    const double thinner_cost = utils::triangle_quality_cost(thin, right_triangle, balanced);
    CHECK(std::isfinite(thinner_cost) && thinner_cost > narrow_cost);
    CHECK(thinner_cost < utils::normal_difference_cost(vertices, equilateral, folded, balanced));

    // The reciprocal length ratios 2 and 1/2 have equal nonzero costs.
    const double too_long = utils::triangle_quality_cost(vertices, equilateral, {.m_target_edge_length = .5});
    const double too_short = utils::triangle_quality_cost(vertices, equilateral, {.m_target_edge_length = 2.});
    CHECK(std::abs(too_long - too_short) < 1e-12);
    CHECK(std::abs(too_long - 3. * std::pow(1. / .8 - 1., 2)) < 1e-12);
    CHECK(utils::triangle_quality_cost(vertices, equilateral, {.m_target_edge_length = 1.}) < 1e-28);
    CHECK(utils::triangle_quality_cost(vertices, equilateral, {.m_target_edge_length = .8}) < .005);
    CHECK(std::abs(utils::triangle_quality_cost(vertices, equilateral, {.m_target_edge_length = 4.}) -
                   3. * std::pow(17. / 8. - 1., 2)) < 1e-12);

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
