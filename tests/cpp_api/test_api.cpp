#include <cpgeo.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <numeric>
#include <type_traits>
#include <utility>

namespace
{
    using namespace cpgeo::api;

    /// Require a property independently of NDEBUG.
    /// @param[in] p_condition Property under test.
    void require(bool p_condition)
    {
        if (!p_condition)
        {
            throw std::runtime_error("CPGEO C++ API check failed");
        }
    }

    /// Exercise both STEP entry points on a reconstructed, well-supported sphere.
    /// @param[in] p_fitted_path Destination for the fitted patch collection.
    /// @param[in] p_direct_path Optional destination for direct surface export.
    void check_step_export(const char *p_fitted_path, const char *p_direct_path)
    {
        // The sparse octahedron below can fold after reconstruction. Use the
        // twelve unit vertices of an icosahedron for the CAD round trip.
        const double minor = 1. / std::hypot(1., std::numbers::phi);
        const double major = minor * std::numbers::phi;
        const double nodes[] = {0, -minor, -major, 0, -minor, major, 0, minor, -major, 0, minor, major,
                                -major, 0, -minor, major, 0, -minor, -major, 0, minor, major, 0, minor,
                                -minor, -major, 0, -minor, major, 0, minor, -major, 0, minor, major, 0};
        const auto mesh = triangulate_reference(nodes);
        CPGEO sphere(MeshView::from(*mesh), {8}, nodes);
        sphere.reconstruct({{0.35, 2}, false, 0.1});
        constexpr FitOptions options{0.02, 16, 16};
        const auto patches = sphere.fit_spline_patches(options);
        require(patches->m_patch_count > 0 && patches->m_max_error <= options.m_tolerance);
        std::fprintf(stderr, "Writing fitted STEP to %s\n", p_fitted_path);
        patches.write_step(p_fitted_path);
        if (p_direct_path)
        {
            std::fprintf(stderr, "Writing direct STEP to %s\n", p_direct_path);
            sphere.export_step(p_direct_path, options);
        }
    }

    /// Expect a native argument error from a failed call.
    /// @param[in] p_call Operation under test.
    void expect_invalid(const auto &p_call)
    {
        try
        {
            p_call();
        }
        catch (const Error &error)
        {
            require(error.status() == CPGEO_INVALID_ARGUMENT);
            return;
        }
        throw std::runtime_error("Expected an invalid argument");
    }
}

/// Check independent ownership, chart data, geometric operations and failed calls.
/// @param[in] p_argc Argument count including the executable.
/// @param[in] p_argv Optional model and STEP output paths for the Python consumer.
/// @return Zero when all checks pass.
int main(int p_argc, char **p_argv)
try
{
    using namespace cpgeo::api;
    static_assert(!std::is_copy_constructible_v<CPGEO> && std::is_nothrow_move_constructible_v<CPGEO>);
    static_assert(!std::is_copy_constructible_v<SurfaceSnapshot>);
    require(abi_version() == CPGEO_ABI_VERSION);
    constexpr cpgeo_sampling_options sampling = CPGEO_SAMPLING_OPTIONS_INIT;
    constexpr cpgeo_reconstruction_options reconstruction = CPGEO_RECONSTRUCTION_OPTIONS_INIT;
    constexpr cpgeo_fit_options fit = CPGEO_FIT_OPTIONS_INIT;
    static_assert(SamplingOptions{}.m_seed_size == sampling.m_seed_size);
    static_assert(SamplingOptions{}.m_smoothing_sweeps == sampling.m_smoothing_sweeps);
    static_assert(ReconstructionOptions{}.m_fit_controls == reconstruction.m_fit_controls);
    static_assert(ReconstructionOptions{}.m_matching_alpha == reconstruction.m_matching_alpha);
    static_assert(FitOptions{}.m_tolerance == fit.m_tolerance);
    static_assert(FitOptions{}.m_target_nodes == fit.m_target_nodes);
    static_assert(FitOptions{}.m_max_spans == fit.m_max_spans);
    set_max_threads(1);
    require(get_max_threads() == 1);

    const double vertices[] = {1, 0, 0, 0, 1, 0, -1, 0, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1};
    const Index triangles[] = {4, 0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 5, 1, 0, 5, 2, 1, 5, 3, 2, 5, 0, 3};
    const double uv[] = {0.2, 0.4, -0.15, 0.6};

    auto triangulation = triangulate_reference(vertices);
    require(triangulation->m_triangle_count == 8);
    auto optimized = optimize_mesh_edges(MeshView::from(*triangulation), 2);
    require(optimized->m_vertex_count == 6);
    const auto reference = uv_to_reference(uv, EvaluationOrder::second);
    require(reference.m_positions.size() == 6 && reference.m_first.size() == 12 && reference.m_second.size() == 24);
    const auto close = [](double p_a, double p_b) { return std::abs(p_a - p_b) < 1e-10; };
    require(std::ranges::equal(reference_to_uv(reference.m_positions), uv, close));

    SurfaceSnapshot snapshot;
    BasisValue basis;
    {
        CPGEO source({vertices, triangles}, {3});
        CPGEO surface = std::move(source);
        require(!source.get() && surface.get());
        require(surface.fixed_control_indices().empty());
        snapshot = surface.snapshot();
        require(snapshot->m_control_mesh.m_vertex_count == 6);
        require(surface.export_html().starts_with("<!doctype html>"));
        const auto physical = surface.evaluate_uv(uv, EvaluationOrder::first);
        require(physical.m_first.size() == 12 && physical.m_second.empty());
        require(std::ranges::equal(physical.m_positions, surface.evaluate_reference(reference.m_positions).m_positions,
                                   close));
        require(surface.evaluate_uv({}).m_positions.empty());
        basis = surface.basis_uv(uv, EvaluationOrder::second);
        const auto sparse = surface.basis_reference(reference.m_positions);
        require(sparse->m_query_count == 2 && !sparse->m_first);
        auto updated = std::to_array(vertices);
        updated[0] = 1.25;
        surface.set_control_points(updated);
        require(surface.snapshot()->m_control_mesh.m_vertices[0] == 1.25);
        expect_invalid([&] { (void)surface.evaluate_uv(Point3{}); });
        expect_invalid([&] { (void)surface.evaluate_reference(Point3{0, 0, 1}, EvaluationOrder::first); });
        expect_invalid([&] { surface.set_control_points(uv); });
        expect_invalid([&] { CPGEO invalid({vertices, triangles}, {3}, uv); });
    }
    require(basis->m_query_count == 2 && basis->m_first && basis->m_second);
    require(close(std::accumulate(basis->m_value, basis->m_value + basis->m_query_point_offsets[1], 0.), 1.));
    require(snapshot->m_control_mesh.m_vertices[0] == 1.);
    CPGEO surface(snapshot);
    snapshot.reset();
    require(surface.snapshot()->m_control_mesh.m_vertex_count == 6);

    require(symmetry_mirror(Axis::x, -0.25) == symmetry_mirror({1, 0, 0}, -0.25));
    require(symmetry_rotation(Axis::z, 3) == symmetry_rotation({0, 0, 1}, 3));
    expect_invalid([] { (void)symmetry_rotation(Axis::x, 0); });
    SymmetryGroup group;
    group.add_generator(symmetry_mirror(Axis::x, -0.25));
    group.m_fixed_control_indices = {0};
    const auto preview = surface.symmetry_preview(group);
    require(preview->m_correspondence.m_transform_count == 2);
    require(std::ranges::equal(group.m_generators, std::span(preview->m_correspondence.m_transforms + 12, 12)));
    SurfaceOptions restored_options{3, group};
    restored_options.m_constraints.m_fixed_control_indices = {0, 1};
    CPGEO stitched(MeshView::from(preview->m_mesh), restored_options, {},
                   SymmetryMapView::from(preview->m_correspondence));
    require(stitched.fixed_control_indices().size() == 2);
    surface.symmetry_apply(group);
    CPGEO restored(surface.snapshot());
    require(restored.fixed_control_indices().size() == 2);
    const auto encoded = surface.save();
    const auto decoded = CPGEO::load(encoded);
    require(decoded.fixed_control_indices() == restored.fixed_control_indices());
    require(decoded.evaluate_uv(uv).m_positions == surface.evaluate_uv(uv).m_positions);
    expect_invalid([] { (void)CPGEO::load(std::span<const std::uint8_t>{}); });
    if (p_argc >= 2)
    {
        std::fprintf(stderr, "Checking model round trip at %s\n", p_argv[1]);
        surface.save(p_argv[1]);
        const auto loaded = CPGEO::load(p_argv[1]);
        require(loaded.snapshot()->m_symmetry.m_transform_count == 2);
        require(loaded.fixed_control_indices() == restored.fixed_control_indices());
    }

    CPGEO sampled({vertices, triangles}, {3}, vertices);
    const auto mesh = sampled.sample_mesh({0.5, 2});
    const auto seeds = sampled.sample_reference_mesh({0.5, 2});
    require(mesh->m_vertex_count == seeds->m_vertex_count);
    sampled.reconstruct({{0.5, 2}, false, 0.1});
    constexpr FitOptions options{0.2, 16, 16};
    const auto patches = sampled.fit_spline_patches(options);
    require(patches->m_patch_count > 0);
    expect_invalid([&] { patches.write_step(""); });
    expect_invalid([&] { sampled.export_step(""); });
    if (p_argc >= 3)
        check_step_export(p_argv[2], p_argc >= 4 ? p_argv[3] : nullptr);
    set_max_threads(0);
    return 0;
}
catch (const std::exception &error)
{
    std::fprintf(stderr, "CPGEO C++ API test failed: %s\n", error.what());
    return 1;
}
