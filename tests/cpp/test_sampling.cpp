#include "mesh_fixture.h"
#include "runtime.h"

using namespace fixture;

/// Checks that the final subdivision leaves no near-coincident neighbors at the waist.
/// @param[in] p_surface Waisted surface whose last split creates a short edge.
static void check_final_short_edges(const CPGEO &p_surface)
{
    constexpr double spacing = .2;
    const auto sample = p_surface.sample_mesh({.m_seed_size = spacing, .m_smoothing_sweeps = 0});
    for (const auto &face : sample.m_topology.triangles())
        for (std::size_t corner = 0; corner < face.size(); ++corner)
        {
            const auto &start = sample.m_vertices[face[corner]];
            const auto &end = sample.m_vertices[face[(corner + 1) % face.size()]];
            CHECK(std::hypot(start[0] - end[0], start[1] - end[1], start[2] - end[2]) >= .5 * spacing);
        }
}

/// Checks the sweep volume bound, fixed seed prefix, and agreement between serial and parallel
/// sampling.
///
/// @return Zero when all acceptance checks pass.
int main()
{
    set_max_threads(1);
    const auto mesh = waisted_mesh(11, 24);
    const CPGEO surface(view(mesh), {.m_influence_count = 12});
    check_final_short_edges(surface);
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
