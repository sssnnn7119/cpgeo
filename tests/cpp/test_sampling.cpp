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
    const Surface surface(view(mesh), {.influence_count = 12});
    const auto seeds = surface.snapshot().reference_nodes;
    constexpr std::size_t fixed = 3;
    const SamplingOptions options{.seed_size = 0.20, .smoothing_sweeps = 1};
    const auto entry = surface.sample_reference_mesh({options.seed_size, 0}, seeds, fixed);
    const auto result = surface.sample_reference_mesh(options, seeds, fixed);
    set_max_threads(4);
    const auto concurrent = surface.sample_reference_mesh(options, seeds, fixed);
    check_reference_mesh(view(entry));
    check_reference_mesh(view(result));
    CHECK(result.vertices.size() == entry.vertices.size() && result.vertices.size() >= fixed);
    CHECK(std::equal(seeds.begin(), seeds.begin()+fixed, result.vertices.begin()));
    // Edge flips follow the sweep and can change polyhedral volume. Measure
    // the two vertex configurations on the same sweep-entry connectivity.
    const double initial_volume = signed_volume(view(entry));
    const double smoothed_volume = signed_volume({result.vertices, entry.triangles});
    CHECK(std::abs(smoothed_volume-initial_volume) <= 0.05*initial_volume + 1e-10);
    CHECK(result.triangles == concurrent.triangles);
    check_points(concurrent.vertices, result.vertices, 1e-9);
    const auto physical = surface.sample_mesh(options, seeds, fixed);
    CHECK(physical.triangles == result.triangles);
    check_points(physical.vertices, surface.evaluate_reference(result.vertices).positions, 1e-9);
}
