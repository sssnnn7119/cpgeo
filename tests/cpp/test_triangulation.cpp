#include "runtime.h"
#include "mesh_fixture.h"
#include "half_edge_mesh.h"
#include "utils/triangulation.h"
#include <limits>

using namespace fixture;

/// Verifies manifold sphere triangulation for near-cocircular latitude rings.
/// The fixed sites retain small trigonometric roundoff across CPU architectures.
static void check_cocircular_rings()
{
    const std::array<Point2, 12> ring{{
        {1, 0},
        {0.86602540378443871, 0.49999999999999994},
        {0.50000000000000011, 0.8660254037844386},
        {6.123233995736766e-17, 1},
        {-0.49999999999999978, 0.86602540378443871},
        {-0.86602540378443871, 0.49999999999999994},
        {-1, 1.2246467991473532e-16},
        {-0.86602540378443882, -0.49999999999999972},
        {-0.50000000000000044, -0.86602540378443837},
        {-1.8369701987210297e-16, -1},
        {0.50000000000000011, -0.8660254037844386},
        {0.86602540378443837, -0.50000000000000044}
    }};
    for (std::size_t ordering_offset = 0; ordering_offset < ring.size(); ++ordering_offset)
    {
        std::vector<Point3> vertices;
        for (const double height : {0., 1., -1.})
        {
            const double scale = height == 0. ? 1. : std::sqrt(2.);
            for (std::size_t ring_index = 0; ring_index < ring.size(); ++ring_index)
            {
                const auto &point = ring[(ring_index + ordering_offset) % ring.size()];
                vertices.push_back({point[0] / scale, point[1] / scale, height / scale});
            }
        }
        vertices.push_back({0., 0., 1.});
        vertices.push_back({0., 0., -1.});
        const auto triangles = utils::triangulate_unit_sphere(vertices);
        CHECK(triangles.triangles().size() == 72);
        check_reference_mesh({vertices, triangles});
    }
}

/// Checks planar Delaunay connectivity, sphere winding, half-edge connectivity, edge flips, and boundary
/// loops.
///
/// @return Zero when all acceptance checks pass.
int main()
{
    cpgeo::set_max_threads(1);
    const double epsilon = std::numeric_limits<double>::epsilon();
    const Point2 origin{0., 0.};
    const Point2 first_offset{1., 1. + epsilon};
    const Point2 second_offset{1. - epsilon, 1.};
    CHECK(utils::planar_determinant(origin, first_offset, second_offset) == epsilon * epsilon);
    CHECK(utils::planar_determinant(origin, second_offset, first_offset) == -epsilon * epsilon);
    CHECK(utils::planar_determinant(origin, first_offset, first_offset) == 0.);
    check_cocircular_rings();
    // Interleave the poles and equator to check faces against the caller's site order.
    const std::array<Point3, 6> octahedron{{{0,0,1}, {0,-1,0}, {-1,0,0}, {0,0,-1}, {1,0,0}, {0,1,0}}};
    const auto faces = utils::triangulate_unit_sphere(octahedron);
    CHECK(faces.triangles().size() == 8);
    check_reference_mesh({octahedron, faces});
    const auto &topology = faces;
    for (Index vertex = 0; vertex < 6; ++vertex) {
        const Index start = topology.outgoing(vertex);
        Index edge = start;
        for (int face = 0; face < 4; ++face) {
            CHECK(topology.origin(edge) == vertex);
            edge = topology.next(topology.twin(edge));
            CHECK((edge == start) == (face == 3));
        }
    }
    CHECK(topology.boundary_loops().empty());
    auto open = faces;
    const auto hole = open.triangles().back();
    open.replace_cavity(std::array<Index, 1>{static_cast<Index>(open.triangles().size() - 1)}, {});
    const auto loops = open.boundary_loops();
    CHECK(loops.size() == 1 && loops[0].size() == 3);
    CHECK(std::is_permutation(hole.begin(), hole.end(), loops[0].begin()));
    auto flipped = topology;
    utils::optimize_edge_flips(octahedron, flipped, 3, octahedron);
    check_reference_mesh({octahedron, flipped});

    const std::array<Point2, 4> points{{{0,0}, {2,0}, {2,1}, {0,2}}};
    const auto planar = utils::triangulate_delaunay(points);
    CHECK(planar.triangles().size() == 2);
    for (const auto &triangle : planar.triangles()) {
        const auto first_vertex = points.at(triangle[0]), second_vertex = points.at(triangle[1]),
                   third_vertex = points.at(triangle[2]);
        CHECK((second_vertex[0] - first_vertex[0]) * (third_vertex[1] - first_vertex[1]) -
                  (second_vertex[1] - first_vertex[1]) * (third_vertex[0] - first_vertex[0]) >
              0);
        CHECK(std::find(triangle.begin(), triangle.end(), 0) != triangle.end() &&
              std::find(triangle.begin(), triangle.end(), 2) != triangle.end());
    }
}
