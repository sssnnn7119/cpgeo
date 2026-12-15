#include "check.h"
#include "half_edge_mesh.h"

#include <stdexcept>
#include <algorithm>
#include <future>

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

/// Verifies batched edits, vertex relabeling and stable read-only sharing.
static void check_mesh_edits()
{
    HalfEdgeMesh staged;
    staged.append_faces({}, 5);
    staged.append_faces(std::array<Triangle, 1>{{{0, 1, 2}}});
    staged.append_faces(std::array<Triangle, 1>{{{0, 2, 3}}});
    staged.validate();
    check_topology(staged);
    CHECK(staged.outgoing(4) == HalfEdgeMesh::m_invalid);

    staged.replace_faces(std::array<Index, 2>{0, 1},
                         std::array<Triangle, 2>{{{0, 1, 3}, {1, 2, 3}}});
    check_topology(staged);
    staged.replace_cavity(std::array<Index, 1>{1}, {});
    CHECK(staged.triangles().size() == 1);
    check_topology(staged);
    staged.append_faces(std::array<Triangle, 1>{{{1, 2, 3}}});
    staged.validate();
    const auto before_reversal = staged;
    staged.reverse_winding();
    check_topology(staged);
    staged.reverse_winding();
    CHECK(std::ranges::equal(staged.triangles(), before_reversal.triangles()));
    const std::array<Index, 5> permutation{3, 2, 1, 0, -1};
    staged.remap_vertices(permutation, 4);
    check_topology(staged);
    CHECK(staged.triangles()[0] == Triangle({3, 2, 0}));

    // A staged cut may have disconnected fans until the surrounding network is joined.
    HalfEdgeMesh incomplete;
    incomplete.append_faces(std::array<Triangle, 2>{{{0, 1, 2}, {0, 3, 4}}}, 5);
    incomplete.remap_vertices(std::array<Index, 5>{4, 3, 2, 1, 0}, 5);
    bool invalid_fan = false;
    try { incomplete.validate(); }
    catch (const std::invalid_argument &) { invalid_fan = true; }
    CHECK(invalid_fan);
    incomplete.replace_cavity(std::array<Index, 1>{1}, {});
    check_topology(incomplete);

    HalfEdgeMesh split(3, {{0, 1, 2}});
    split.remesh_edges(std::array<std::array<Index, 3>, 1>{{{0, 1, 3}}},
                       std::array<Index, 3>{-1, -1, -1}, std::array<Index, 4>{0, 1, 2, 3}, 4);
    CHECK(split.triangles().size() == 2);
    check_topology(split);
    split.remesh_edges({}, std::array<Index, 4>{-1, -1, -1, 0},
                       std::array<Index, 4>{0, 1, 2, -1}, 3);
    CHECK(split.triangles().size() == 1 && split.triangles()[0] == Triangle({0, 1, 2}));
    check_topology(split);

    const auto saved = split;
    bool invalid_edit = false;
    try { split.replace_faces(std::array<Index, 1>{0}, std::array<Triangle, 1>{{{0, 1, 7}}}); }
    catch (const std::invalid_argument &) { invalid_edit = true; }
    CHECK(invalid_edit && std::ranges::equal(saved.triangles(), split.triangles()));
    invalid_edit = false;
    try { split.remesh_edges({}, {}, {}, 3); }
    catch (const std::invalid_argument &) { invalid_edit = true; }
    CHECK(invalid_edit && std::ranges::equal(saved.triangles(), split.triangles()));

    staged.validate();
    std::vector<std::future<void>> readers;
    for (std::size_t reader_index = 0; reader_index < 4; ++reader_index)
        readers.push_back(std::async(std::launch::async, [&staged] { check_topology(staged); }));
    for (auto &reader : readers)
        reader.get();
}

/// Checks closed and open fans, boundary cycles, local flips, and topology validation.
/// @return Zero when all acceptance checks pass.
int main()
{
    check_mesh_edits();
    const HalfEdgeMesh empty(0, {});
    CHECK(empty.boundary_loops().empty());

    HalfEdgeMesh disk(5, {{0, 1, 2}, {0, 2, 3}});
    const std::vector<std::vector<Index>> rim{{0, 1, 2, 3}};
    CHECK(disk.boundary_loops() == rim && disk.outgoing(4) == HalfEdgeMesh::m_invalid);
    CHECK(!disk.flip_edge(0));
    const auto diagonal = disk.edge_flip_candidate(2);
    CHECK(disk.flip_edge(diagonal));
    CHECK(!disk.flip_edge(diagonal));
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
    std::vector<Index> forward, reverse;
    sphere.visit_closed_fan(4, [&](const Index p_edge) { forward.push_back(p_edge); });
    sphere.visit_closed_fan(4, [&](const Index p_edge) { reverse.push_back(p_edge); }, true);
    CHECK(forward.size() == 4 && forward.front() == sphere.outgoing(4));
    std::reverse(forward.begin() + 1, forward.end());
    CHECK(forward == reverse);
    for (Index edge = 0; edge < 24; ++edge) {
        const auto candidate = sphere.edge_flip_candidate(edge);
        if (sphere.flip_edge(candidate)) {
            for (std::size_t side = 0; side < 2; ++side) {
                Index slot = side == 0 ? candidate.m_half_edge : candidate.m_twin;
                for (const Index vertex : candidate.m_replacement_faces[side]) {
                    CHECK(sphere.origin(slot) == vertex);
                    slot = HalfEdgeMesh::next(slot);
                }
            }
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
