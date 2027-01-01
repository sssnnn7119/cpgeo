#include "mesh_fixture.h"
#include "detail/face_index.h"
#include "detail/surface_symmetry.h"
#include "runtime.h"
#include "utils/mesh_quality.h"

#include <filesystem>
#include <iostream>
#include <string_view>

using namespace fixture;

/// Checks a closed genus-zero mesh with nondegenerate triangles.
/// @param[in] p_mesh Physical sample or control mesh.
static void check_mesh(const TriangleMesh &p_mesh)
{
    p_mesh.m_topology.validate();
    CHECK(p_mesh.m_topology.triangles().size() + 4 == 2 * p_mesh.m_vertices.size());
    for (const auto &face : p_mesh.m_topology.triangles())
        CHECK(utils::triangle_minimum_angle(p_mesh.m_vertices, face) > 0.);
}

/// Checks intersections on the sampled shell used by the volume mesher.
/// @param[in] p_mesh Sampled physical surface.
static void check_shell(const TriangleMesh &p_mesh)
{
    check_mesh(p_mesh);
    detail::SurfaceSymmetry::validate_seams(p_mesh, 0);
}

/// Checks the two shells supplied to the volume mesher against each other.
/// @param[in] p_outer Outer wall in physical coordinates.
/// @param[in] p_cavity Inner wall in physical coordinates.
static void check_clearance(const TriangleMesh &p_outer, const TriangleMesh &p_cavity)
{
    const detail::FaceIndex outer_faces(p_outer.m_vertices, p_outer.m_topology);
    auto points = p_outer.m_vertices;
    points.insert(points.end(), p_cavity.m_vertices.begin(), p_cavity.m_vertices.end());
    for (auto triangle : p_cavity.m_topology.triangles())
    {
        for (auto &vertex : triangle)
            vertex += static_cast<Index>(p_outer.m_vertices.size());
        CHECK(!outer_faces.intersects(points, {}, std::array<Triangle, 1>{triangle}));
    }
}

/// Replays the original two-sweep meshing request and the four-sweep reconstruction.
/// @param[in] p_path Archived surface before the failed iteration.
/// @param[in] p_fixed_count Number of fixed end-cap controls.
/// @return Samples before and after reconstruction.
static std::pair<TriangleMesh, TriangleMesh> replay(const std::filesystem::path &p_path, std::size_t p_fixed_count)
{
    std::cerr << p_path.filename() << " - direct sampling\n";
    auto surface = CPGEO::load(p_path);
    const auto before = surface.snapshot();
    const auto &fixed = before.m_options.m_constraints.m_fixed_control_indices;
    CHECK(fixed.size() == p_fixed_count);
    auto direct = surface.sample_mesh({1., 2});
    check_shell(direct);

    std::cerr << p_path.filename() << " - reconstruction and symmetry\n";
    surface.reconstruct({{1., 4}, true, 0.1});
    const auto after = surface.snapshot();
    check_mesh(after.m_control_mesh);
    check_reference_mesh({after.m_reference_nodes, after.m_control_mesh.m_topology});
    CHECK(signed_volume(view(before.m_control_mesh)) * signed_volume(view(after.m_control_mesh)) > 0);
    CHECK(after.m_symmetry.m_transforms.size() == 12);
    detail::SurfaceSymmetry::validate_restored(after);
    const auto mapped = surface.fixed_control_indices();
    CHECK(mapped.size() == fixed.size());
    for (std::size_t position = 0; position < fixed.size(); ++position)
        CHECK(after.m_control_mesh.m_vertices.at(mapped[position]) == before.m_control_mesh.m_vertices.at(fixed[position]));

    std::cerr << p_path.filename() << " - sampling after reconstruction\n";
    auto rebuilt = surface.sample_mesh({1., 2});
    check_shell(rebuilt);
    return {std::move(direct), std::move(rebuilt)};
}

/// Replays both walls of each extension actuator checkpoint in models.json.
/// @param[in] p_count Program name plus four arguments per wall pair.
/// @param[in] p_arguments Outer filename, rebuild flag, cavity filename and rebuild flag.
/// @return Zero when all archived checkpoints pass.
int main(int p_count, char **p_arguments)
{
    set_max_threads(2);
    const std::filesystem::path directory(EXTENSION_DATA_DIR);
    constexpr int arguments_per_pair = 4;
    CHECK(p_count > 1 && (p_count - 1) % arguments_per_pair == 0);
    for (int offset = 1; offset < p_count; offset += arguments_per_pair)
    {
        const auto [outer, rebuilt_outer] = replay(directory / p_arguments[offset], 432);
        const auto [cavity, rebuilt_cavity] = replay(directory / p_arguments[offset + 2], 0);
        const bool rebuild_outer = std::string_view(p_arguments[offset + 1]) == "ON";
        const bool rebuild_cavity = std::string_view(p_arguments[offset + 3]) == "ON";
        check_clearance(rebuild_outer ? rebuilt_outer : outer, rebuild_cavity ? rebuilt_cavity : cavity);
        if (!rebuild_outer || !rebuild_cavity)
            check_clearance(rebuilt_outer, rebuilt_cavity);
    }
}
