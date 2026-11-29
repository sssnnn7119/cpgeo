#include "check.h"
#include "half_edge_mesh.h"

#include <stdexcept>

using cpgeo::Index;
using cpgeo::Triangle;
using cpgeo::HalfEdgeMesh;

/// Checks edge pairs, directed ends, face cycles, and the fan at each vertex.
/// @param[in] mesh Half-edge mesh to traverse.
static void check_topology(const HalfEdgeMesh &mesh)
{
    std::vector<std::size_t> degree(mesh.vertex_count());
    for (std::size_t f = 0; f < mesh.triangles().size(); ++f) {
        for (int i = 0; i < 3; ++i) {
            const Index edge = static_cast<Index>(3 * f + i);
            const Index next = mesh.next(edge);
            const Index opposite = mesh.twin(edge);
            CHECK(mesh.next(mesh.next(next)) == edge);
            CHECK(mesh.origin(edge) == mesh.triangles()[f][i]);
            ++degree[mesh.origin(edge)];
            if (opposite == HalfEdgeMesh::invalid) {
                CHECK(mesh.outgoing(mesh.origin(edge)) == edge);
            } else {
                CHECK(mesh.twin(opposite) == edge);
                CHECK(mesh.origin(opposite) == mesh.origin(next));
                CHECK(mesh.origin(mesh.next(opposite)) == mesh.origin(edge));
            }
        }
    }
    for (std::size_t vertex = 0; vertex < degree.size(); ++vertex) {
        const Index start = mesh.outgoing(static_cast<Index>(vertex));
        Index edge = start;
        std::size_t visited = 0;
        while (edge != HalfEdgeMesh::invalid) {
            CHECK(mesh.origin(edge) == static_cast<Index>(vertex));
            CHECK(++visited <= degree[vertex]);
            edge = mesh.twin(mesh.next(mesh.next(edge)));
            if (edge == start)
                break;
        }
        CHECK(visited == degree[vertex]);
    }
}

/// Checks rejection of a malformed manifold.
/// @param[in] faces Triangle connectivity over at most six vertices.
static void check_invalid(const std::vector<Triangle> &faces)
{
    try {
        const HalfEdgeMesh mesh(6, faces);
    } catch (const std::invalid_argument &) {
        return;
    }
    CHECK(false);
}

/// Checks closed and open fans, boundary cycles, local flips, and topology validation.
/// @return Zero when all acceptance checks pass.
int main()
{
    const HalfEdgeMesh empty(0, {});
    CHECK(empty.boundary_loops().empty());

    HalfEdgeMesh disk(5, {{0, 1, 2}, {0, 2, 3}});
    const std::vector<std::vector<Index>> rim{{0, 1, 2, 3}};
    CHECK(disk.boundary_loops() == rim && disk.outgoing(4) == HalfEdgeMesh::invalid);
    CHECK(!disk.flip_edge(0));
    CHECK(disk.flip_edge(2));
    CHECK(disk.origin(2) == 1 && disk.origin(disk.twin(2)) == 3);
    CHECK(disk.boundary_loops() == rim);
    check_topology(disk);

    const HalfEdgeMesh ring(8, {{0,1,4}, {1,5,4}, {1,2,5}, {2,6,5},
                                {2,3,6}, {3,7,6}, {3,0,7}, {0,4,7}});
    const std::vector<std::vector<Index>> rims{{0,1,2,3}, {4,7,6,5}};
    CHECK(ring.boundary_loops() == rims);
    check_topology(ring);

    HalfEdgeMesh sphere(6, {{4,0,1}, {4,1,2}, {4,2,3}, {4,3,0},
                            {5,1,0}, {5,2,1}, {5,3,2}, {5,0,3}});
    CHECK(sphere.boundary_loops().empty());
    for (Index edge = 0; edge < 24; ++edge) {
        if (sphere.flip_edge(edge)) {
            check_topology(sphere);
            CHECK(sphere.flip_edge(edge));
            check_topology(sphere);
        }
    }
    HalfEdgeMesh tetrahedron(4, {{0,1,2}, {1,0,3}, {3,0,2}, {1,3,2}});
    CHECK(!tetrahedron.flip_edge(0));
    check_topology(tetrahedron);

    check_invalid({{0,1,6}});
    check_invalid({{0,-1,1}});
    check_invalid({{0,0,1}});
    check_invalid({{0,1,2}, {2,1,0}});
    check_invalid({{0,1,2}, {0,1,3}});
    check_invalid({{0,1,2}, {1,0,3}, {0,1,4}});
    check_invalid({{0,1,2}, {0,3,4}});
}
