#include "runtime.h"
#include "mesh_fixture.h"
#include "half_edge_mesh.h"
#include "utils/triangulation.h"

using namespace fixture;

/// Checks planar Delaunay connectivity, sphere winding, half-edge connectivity, edge flips, and boundary
/// loops.
///
/// @return Zero when all acceptance checks pass.
int main()
{
    cpgeo::set_max_threads(1);
    // Interleave the poles and equator to check faces against the caller's site order.
    const std::array<Point3, 6> octahedron{{{0,0,1}, {0,-1,0}, {-1,0,0}, {0,0,-1}, {1,0,0}, {0,1,0}}};
    const auto faces = utils::triangulate_unit_sphere(octahedron);
    CHECK(faces.size() == 8);
    check_reference_mesh({octahedron, faces});
    const HalfEdgeMesh topology(octahedron.size(), faces);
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
    const auto hole = open.back();
    open.pop_back();
    const auto loops = HalfEdgeMesh(octahedron.size(), open).boundary_loops();
    CHECK(loops.size() == 1 && loops[0].size() == 3);
    CHECK(std::is_permutation(hole.begin(), hole.end(), loops[0].begin()));
    const auto flipped = utils::optimize_edge_flips(octahedron, topology, 3, octahedron);
    check_reference_mesh({octahedron, flipped.triangles()});

    const std::array<Point2, 4> points{{{0,0}, {2,0}, {2,1}, {0,2}}};
    const auto planar = utils::triangulate_delaunay(points);
    CHECK(planar.size() == 2);
    for (const auto &t : planar) {
        const auto a = points.at(t[0]), b = points.at(t[1]), c = points.at(t[2]);
        CHECK((b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0]) > 0);
        CHECK(std::find(t.begin(), t.end(), 0) != t.end() && std::find(t.begin(), t.end(), 2) != t.end());
    }
}
