#include "mesh_fixture.h"
#include "runtime.h"

#include <stdexcept>

using namespace fixture;

/// Restore a moved control mesh and its original reference domain from native bytes.
/// @return Zero after the archive and the independent surface pass all checks.
int main()
{
    set_max_threads(1);
    SurfaceOptions options{.m_influence_count = 8};
    options.m_constraints.m_fixed_control_indices = {7, 1, 13};
    CPGEO surface(waisted_mesh(), options);
    auto controls = surface.snapshot().m_control_mesh.m_vertices;
    controls[2][0] += 0.1;
    surface.set_control_points(controls);
    const auto before = surface.snapshot();
    auto bytes = surface.save();
    CHECK(!bytes.empty());
    const auto restored = CPGEO::load(bytes);
    bytes.clear();
    const auto after = restored.snapshot();
    CHECK(after.m_options.m_influence_count == options.m_influence_count);
    CHECK(restored.fixed_control_indices() == options.m_constraints.m_fixed_control_indices);
    CHECK(after.m_control_mesh.m_vertices == controls);
    CHECK(std::ranges::equal(before.m_control_mesh.m_topology.triangles(),
                             after.m_control_mesh.m_topology.triangles()));
    CHECK(before.m_reference_nodes == after.m_reference_nodes);
    CHECK(before.m_thresholds == after.m_thresholds);
    CHECK(restored.evaluate_reference(before.m_reference_nodes).m_positions ==
          surface.evaluate_reference(before.m_reference_nodes).m_positions);
    try
    {
        (void)CPGEO::load(bytes);
        CHECK(false);
    }
    catch (const std::invalid_argument &)
    {
    }
}
