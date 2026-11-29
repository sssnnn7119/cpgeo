#include "mesh_fixture.h"
#include "runtime.h"

using namespace fixture;

/// Checks that a knot partition increases from zero to one within the supplied span limit.
///
/// @param[in] breaks Distinct knot values for one patch axis.
/// @param[in] max_spans Maximum permitted number of intervals along that axis.
static void check_breaks(const std::vector<double> &breaks, std::size_t max_spans)
{
    CHECK(breaks.size() >= 2 && breaks.size() - 1 <= max_spans);
    CHECK(breaks.front() == 0 && breaks.back() == 1);
    for (std::size_t i = 1; i < breaks.size(); ++i) CHECK(breaks[i] > breaks[i-1]);
}

/// Checks bicubic patch layout, root-face coverage, and the reported fit error against the
/// requested tolerance.
///
/// @return Zero when all acceptance checks pass.
int main()
{
    set_max_threads(1);
    const auto mesh = waisted_mesh();
    const Surface surface(view(mesh), {.influence_count = 12});
    const FitOptions options{.tolerance = 0.05, .max_spans = 64, .target_nodes = 16};
    const auto fit = surface.fit_spline_patches(options);
    CHECK(!fit.patches.empty());
    CHECK(fit.rms_error >= 0 && fit.rms_error <= fit.max_error && fit.max_error <= options.tolerance);
    std::array<bool, 6> covered{};
    for (const auto &patch : fit.patches) {
        covered.at(patch.root_face) = true;
        CHECK(patch.bounds[0] < patch.bounds[1] && patch.bounds[2] < patch.bounds[3]);
        check_breaks(patch.u_breaks, options.max_spans);
        check_breaks(patch.v_breaks, options.max_spans);
        CHECK(patch.poles.size() == (patch.u_breaks.size()+2)*(patch.v_breaks.size()+2));
        for (const auto &p : patch.poles)
            for (double coordinate : p) CHECK(std::isfinite(coordinate));
    }
    CHECK(std::all_of(covered.begin(), covered.end(), [](bool present) { return present; }));
}
