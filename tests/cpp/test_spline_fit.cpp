#include "mesh_fixture.h"
#include "runtime.h"
#include <map>

using namespace fixture;

/// Checks that a knot partition increases from zero to one within the supplied span limit.
///
/// @param[in] p_breaks Distinct knot values for one patch axis.
/// @param[in] p_max_spans Maximum permitted number of intervals along that axis.
static void check_breaks(const std::vector<double> &p_breaks, std::size_t p_max_spans)
{
    CHECK(p_breaks.size() >= 2 && p_breaks.size() - 1 <= p_max_spans);
    CHECK(p_breaks.front() == 0 && p_breaks.back() == 1);
    for (std::size_t break_index = 1; break_index < p_breaks.size(); ++break_index)
        CHECK(p_breaks[break_index] > p_breaks[break_index - 1]);
}

/// Checks bicubic patch layout, root-face coverage, and the reported fit error against the
/// requested tolerance.
///
/// @return Zero when all acceptance checks pass.
int main()
{
    set_max_threads(1);
    const auto mesh = waisted_mesh();
    const CPGEO surface(view(mesh), {.m_influence_count = 12});
    const FitOptions options{.m_tolerance = 0.05, .m_max_spans = 64, .m_target_nodes = 16};
    const auto fit = surface.fit_spline_patches(options);
    CHECK(!fit.m_patches.empty());
    CHECK(fit.m_rms_error >= 0 && fit.m_rms_error <= fit.m_max_error && fit.m_max_error <= options.m_tolerance);
    set_max_threads(4);
    const auto parallel_fit = surface.fit_spline_patches(options);
    CHECK(parallel_fit.m_patches.size() == fit.m_patches.size());
    CHECK(parallel_fit.m_max_error == fit.m_max_error);
    CHECK(parallel_fit.m_rms_error == fit.m_rms_error);
    CHECK(parallel_fit.m_max_seam_angle_deg == fit.m_max_seam_angle_deg);
    std::array<bool, 6> covered{};
    std::map<Point3, std::size_t> boundary_counts;
    for (std::size_t patch_index = 0; patch_index < fit.m_patches.size(); ++patch_index) {
        const auto &patch = fit.m_patches[patch_index];
        const auto &parallel_patch = parallel_fit.m_patches[patch_index];
        CHECK(parallel_patch.m_root_face == patch.m_root_face && parallel_patch.m_bounds == patch.m_bounds);
        CHECK(parallel_patch.m_u_breaks == patch.m_u_breaks && parallel_patch.m_v_breaks == patch.m_v_breaks);
        CHECK(parallel_patch.m_poles == patch.m_poles);
        covered.at(patch.m_root_face) = true;
        CHECK(patch.m_bounds[0] < patch.m_bounds[1] && patch.m_bounds[2] < patch.m_bounds[3]);
        check_breaks(patch.m_u_breaks, options.m_max_spans);
        check_breaks(patch.m_v_breaks, options.m_max_spans);
        CHECK(patch.m_poles.size() == (patch.m_u_breaks.size()+2)*(patch.m_v_breaks.size()+2));
        const auto u_count = patch.m_u_breaks.size() + 2, v_count = patch.m_v_breaks.size() + 2;
        for (std::size_t u_index = 0; u_index < u_count; ++u_index)
            for (std::size_t v_index = 0; v_index < v_count; ++v_index)
                if (u_index == 0 || v_index == 0 || u_index + 1 == u_count || v_index + 1 == v_count)
                    ++boundary_counts[patch.m_poles[u_index * v_count + v_index]];
        for (const auto &spline_pole : patch.m_poles)
            for (double coordinate : spline_pole) CHECK(std::isfinite(coordinate));
    }
    for (const auto &entry : boundary_counts) CHECK(entry.second >= 2);
    CHECK(std::all_of(covered.begin(), covered.end(), [](bool p_present) { return p_present; }));
}
