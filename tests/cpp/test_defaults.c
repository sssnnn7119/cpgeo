#include "check.h"
#include <cpgeo.h>

// Checks ABI revision, status width, and the C99 default option initializers.
int main(void)
{
    const cpgeo_surface_options surface = CPGEO_SURFACE_OPTIONS_INIT;
    const cpgeo_reconstruction_options reconstruction = CPGEO_RECONSTRUCTION_OPTIONS_INIT;
    const cpgeo_sampling_options sampling = CPGEO_SAMPLING_OPTIONS_INIT;
    const cpgeo_fit_options fit = CPGEO_FIT_OPTIONS_INIT;
    const cpgeo_symmetry_mirror_options mirror = CPGEO_SYMMETRY_MIRROR_OPTIONS_INIT;
    const cpgeo_symmetry_rotational_options rotation = CPGEO_SYMMETRY_ROTATIONAL_OPTIONS_INIT;
    CHECK(CPGEO_ABI_VERSION == 1 && CPGEO_OK == 0 && sizeof(cpgeo_status) == 4);
    CHECK(surface.m_influence_count == 20);
    CHECK(cpgeo_abi_version() == CPGEO_ABI_VERSION);
    size_t limit = 99;
    CHECK(cpgeo_get_max_threads(&limit) == CPGEO_OK && limit == 0);
    CHECK(cpgeo_set_max_threads(4) == CPGEO_OK);
    CHECK(cpgeo_get_max_threads(NULL) == CPGEO_INVALID_ARGUMENT);
    CHECK(cpgeo_get_max_threads(&limit) == CPGEO_OK && limit == 4);
    CHECK(cpgeo_set_max_threads(0) == CPGEO_OK);
    CHECK(cpgeo_get_max_threads(&limit) == CPGEO_OK && limit == 0);
    CHECK(sampling.m_seed_size == 1.0 && sampling.m_smoothing_sweeps == 10);
    CHECK(reconstruction.m_sampling.m_seed_size == sampling.m_seed_size);
    CHECK(reconstruction.m_sampling.m_smoothing_sweeps == sampling.m_smoothing_sweeps);
    CHECK(reconstruction.m_fit_controls == 1 && reconstruction.m_matching_alpha == 0.1);
    CHECK(fit.m_tolerance == 0.01 && fit.m_max_spans == 64 && fit.m_target_nodes == 64);
    CHECK(mirror.m_plane == CPGEO_PLANE_YZ && mirror.m_keep_positive == 1 && mirror.m_plane_offset == 0.0);
    CHECK(rotation.m_periods == 2);
    return 0;
}
