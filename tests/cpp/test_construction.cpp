#include "mesh_fixture.h"
#include "runtime.h"
#include <stdexcept>

using namespace fixture;

/// Checks reference coverage, support radii, and state preservation across a coordinate update
/// and a rejected mesh replacement.
///
/// @param[in] p_mesh Triangle mesh in physical space.
static void check_construction(const TriangleMesh &p_mesh)
{
    CPGEO surface(view(p_mesh), {.m_influence_count = 8});
    const auto before = surface.snapshot();
    CHECK(before.m_control_mesh.m_vertices == p_mesh.m_vertices);
    CHECK(std::ranges::equal(before.m_control_mesh.m_topology.triangles(), p_mesh.m_topology.triangles()));
    CHECK(before.m_reference_nodes.size() == p_mesh.m_vertices.size());
    check_reference_mesh({before.m_reference_nodes, before.m_control_mesh.m_topology});
    CHECK(signed_volume(view(p_mesh)) * signed_volume(view(before.m_control_mesh)) > 0);
    CHECK(before.m_thresholds.size() == before.m_reference_nodes.size());
    for (std::size_t node_index = 0; node_index < before.m_reference_nodes.size(); ++node_index) {
        const auto &reference_node = before.m_reference_nodes[node_index];
        std::vector<double> distances;
        for (std::size_t neighbor_index = 0; neighbor_index < before.m_reference_nodes.size(); ++neighbor_index) {
            if (node_index == neighbor_index) continue;
            const auto &neighbor_node = before.m_reference_nodes[neighbor_index];
            distances.push_back(std::hypot(reference_node[0] - neighbor_node[0],
                                           reference_node[1] - neighbor_node[1],
                                           reference_node[2] - neighbor_node[2]));
        }
        std::sort(distances.begin(), distances.end());
        CHECK(std::abs(before.m_thresholds[node_index] - distances.at(7)) < 1e-10);
    }

    auto controls = p_mesh.m_vertices;
    for (auto &control_point : controls) control_point[0] += 0.75;
    surface.set_control_points(controls);
    const auto moved = surface.snapshot();
    CHECK(moved.m_control_mesh.m_vertices == controls && before.m_control_mesh.m_vertices == p_mesh.m_vertices);
    CHECK(moved.m_reference_nodes == before.m_reference_nodes && moved.m_thresholds == before.m_thresholds);
    auto open = p_mesh;
    open.m_topology.replace_cavity(std::array<Index, 1>{static_cast<Index>(open.m_topology.triangles().size() - 1)}, {});
    try {
        CPGEO rejected(view(open), {.m_influence_count = 8});
        CHECK(false);
    } catch (const std::invalid_argument &) {}
    const auto after = surface.snapshot();
    CHECK(after.m_control_mesh.m_vertices == controls && std::ranges::equal(after.m_control_mesh.m_topology.triangles(), moved.m_control_mesh.m_topology.triangles()));
    CHECK(after.m_reference_nodes == moved.m_reference_nodes && after.m_thresholds == moved.m_thresholds);
}

/// Checks that both input windings survive parameterization and invalid input rejection.
///
/// @return Zero when all acceptance checks pass.
int main()
{
    set_max_threads(1);
    auto mesh = waisted_mesh();
    check_construction(mesh);
    mesh.m_topology.reverse_winding();
    check_construction(mesh);
}
