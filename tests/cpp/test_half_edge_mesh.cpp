#include "check.h"
#include "half_edge_mesh.h"

#include <stdexcept>

using cpgeo::Index;
using cpgeo::Triangle;
using cpgeo::HalfEdgeMesh;

/// Checks edge pairs, directed ends, face cycles, and the fan at each vertex.
/// @param[in] p_mesh Half-edge mesh to traverse.
static void check_topology(const HalfEdgeMesh &p_mesh)
{
    std::vector<std::size_t> degree(p_mesh.vertex_count());
    for (std::size_t face_index = 0; face_index < p_mesh.triangles().size(); ++face_index) {
        for (int corner_index = 0; corner_index < 3; ++corner_index) {
            const Index edge = static_cast<Index>(3 * face_index + corner_index);
            const Index next = p_mesh.next(edge);
            const Index opposite = p_mesh.twin(edge);
            CHECK(p_mesh.next(p_mesh.next(next)) == edge);
            CHECK(p_mesh.origin(edge) == p_mesh.triangles()[face_index][corner_index]);
            ++degree[p_mesh.origin(edge)];
            if (opposite == HalfEdgeMesh::m_invalid) {
                CHECK(p_mesh.outgoing(p_mesh.origin(edge)) == edge);
            } else {
                CHECK(p_mesh.twin(opposite) == edge);
                CHECK(p_mesh.origin(opposite) == p_mesh.origin(next));
                CHECK(p_mesh.origin(p_mesh.next(opposite)) == p_mesh.origin(edge));
            }
        }
    }
    for (std::size_t vertex = 0; vertex < degree.size(); ++vertex) {
        const Index start = p_mesh.outgoing(static_cast<Index>(vertex));
        Index edge = start;
        std::size_t visited = 0;
        while (edge != HalfEdgeMesh::m_invalid) {
            CHECK(p_mesh.origin(edge) == static_cast<Index>(vertex));
            CHECK(++visited <= degree[vertex]);
            edge = p_mesh.twin(p_mesh.next(p_mesh.next(edge)));
            if (edge == start)
                break;
        }
        CHECK(visited == degree[vertex]);
    }
}

/// Checks rejection of a malformed manifold.
/// @param[in] p_faces Triangle connectivity over at most six vertices.
static void check_invalid(const std::vector<Triangle> &p_faces)
{
    try {
        const HalfEdgeMesh mesh(6, p_faces);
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
    CHECK(disk.boundary_loops() == rim && disk.outgoing(4) == HalfEdgeMesh::m_invalid);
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
