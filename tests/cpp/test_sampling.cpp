#include "mesh_fixture.h"
#include "runtime.h"

using namespace fixture;

/// Checks the sweep volume bound, fixed seed prefix, and agreement between serial and parallel
/// sampling.
///
/// @return Zero when all acceptance checks pass.
int main()
{
    set_max_threads(1);
    const auto mesh = waisted_mesh(11, 24);
    const Surface surface(view(mesh), {.m_influence_count = 12});
    const auto seeds = surface.snapshot().m_reference_nodes;
    constexpr std::size_t fixed = 3;
    const SamplingOptions options{.m_seed_size = 0.20, .m_smoothing_sweeps = 1};
    const auto entry = surface.sample_reference_mesh({options.m_seed_size, 0}, seeds, fixed);
    const auto result = surface.sample_reference_mesh(options, seeds, fixed);
    set_max_threads(4);
    const auto concurrent = surface.sample_reference_mesh(options, seeds, fixed);
    check_reference_mesh(view(entry));
    check_reference_mesh(view(result));
    CHECK(result.m_vertices.size() == entry.m_vertices.size() && result.m_vertices.size() >= fixed);
    CHECK(std::equal(seeds.begin(), seeds.begin()+fixed, result.m_vertices.begin()));
    // Edge flips follow the sweep and can change polyhedral volume. Measure
    // the two vertex configurations on the same sweep-entry connectivity.
    const double initial_volume = signed_volume(view(entry));
    const double smoothed_volume = signed_volume({result.m_vertices, entry.m_topology});
    CHECK(std::abs(smoothed_volume-initial_volume) <= 0.05*initial_volume + 1e-10);
    CHECK(std::ranges::equal(result.m_topology.triangles(), concurrent.m_topology.triangles()));
    check_points(concurrent.m_vertices, result.m_vertices, 1e-9);
    const auto physical = surface.sample_mesh(options, seeds, fixed);
    CHECK(std::ranges::equal(physical.m_topology.triangles(), result.m_topology.triangles()));
    check_points(physical.m_vertices, surface.evaluate_reference(result.m_vertices).m_positions, 1e-9);
}
