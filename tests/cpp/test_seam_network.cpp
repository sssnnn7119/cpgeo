#include "detail/surface_builder.h"
#include "detail/surface_mapper.h"
#include "detail/surface_symmetry.h"
#include "half_edge_mesh.h"
#include "mesh_fixture.h"
#include "utils/symmetry_generators.h"

#include <future>
#include <set>

using namespace fixture;

/// Checks that mirror spacing moves a retained sample along the curved source equator.
static void check_mirror_sample_spacing()
{
    const auto mesh = waisted_mesh(9, 8);
    auto nodes = mesh.m_vertices;
    for (auto &node : nodes)
    {
        const double norm = std::sqrt(dot_product(node, node));
        for (auto &component : node)
            component /= norm;
    }
    const auto source = detail::SurfaceBuilder{}.build(mesh, {.m_influence_count = 14}, {}, nodes);
    auto samples = source.m_geometry;
    for (auto &node : samples.m_reference_nodes)
    {
        const auto original = node;
        node[0] = original[0] * std::cos(.01) - original[1] * std::sin(.01);
        node[1] = original[1] * std::cos(.01) + original[0] * std::sin(.01);
    }
    auto &positions = samples.m_control_mesh.m_vertices;
    positions = detail::SurfaceMapper{}.evaluate_reference(source, samples.m_reference_nodes).m_positions;
    const AffineTransform mirror_y{1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1, 0};
    const AffineTransform mirror_x{-1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
    constexpr double spacing = .25;
    const auto result = detail::SurfaceSymmetry{}.build_group(samples, {{mirror_y, mirror_x}, spacing},
                                                               std::cref(source));
    CHECK(result.m_mesh.m_topology.boundary_loops().empty());
    const auto &equator = positions[1 + 4 * 8];
    const auto distance = [&](const Point3 &p_point) {
        return std::hypot(p_point[0] - equator[0], p_point[1] - equator[1], p_point[2] - equator[2]);
    };
    const auto &adjusted = *std::ranges::min_element(result.m_mesh.m_vertices, {}, distance);
    CHECK(equator[1] < .09 * spacing);
    CHECK(adjusted[1] > .15 * spacing && distance(adjusted) <= .25 * spacing);

    // Independently invert the equator by its monotone Y coordinate.
    double lower = 0., upper = .2;
    for (int step = 0; step < 48; ++step)
    {
        const double angle = .5 * (lower + upper);
        const auto point = detail::SurfaceMapper::evaluate_position(source, {std::cos(angle), std::sin(angle), 0.});
        if (point[1] < adjusted[1])
            lower = angle;
        else
            upper = angle;
    }
    const auto expected = detail::SurfaceMapper::evaluate_position(source, {std::cos(lower), std::sin(lower), 0.});
    CHECK(std::hypot(adjusted[0] - expected[0], adjusted[1] - expected[1], adjusted[2] - expected[2]) < 1e-9);
}

/// Verifies that a near-plane interior dent survives boundary-connected collar erosion.
static void check_interior_dent()
{
    auto mesh = waisted_mesh(9, 32);
    const Index dent_vertex = 1 + 4 * 32;
    mesh.m_vertices[dent_vertex][0] = .01;
    std::vector<double> clearance;
    for (const auto &position : mesh.m_vertices)
        clearance.push_back(position[0]);
    SurfaceSnapshot snapshot;
    snapshot.m_control_mesh = mesh;
    const AffineTransform mirror{-1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
    const auto result = detail::SurfaceSymmetry{}.build_group(snapshot, {{mirror}, .12 / .18});
    CHECK(std::ranges::find(result.m_mesh.m_vertices, mesh.m_vertices[dent_vertex]) !=
          result.m_mesh.m_vertices.end());
    std::vector<char> retained_controls(mesh.m_vertices.size());
    for (const auto &relation : result.m_correspondence.m_relations)
        if (relation[2] == 0)
        {
            const auto source = std::ranges::find(mesh.m_vertices, result.m_mesh.m_vertices[relation[0]]);
            CHECK(source != mesh.m_vertices.end());
            retained_controls[source - mesh.m_vertices.begin()] = true;
        }
    std::vector<Triangle> retained_triangles;
    std::vector<char> retained_faces(mesh.m_topology.triangles().size());
    for (std::size_t face_index = 0; face_index < mesh.m_topology.triangles().size(); ++face_index)
    {
        retained_faces[face_index] =
            std::ranges::all_of(mesh.m_topology.triangles()[face_index], [&](const Index p_vertex_index) {
                return retained_controls[p_vertex_index];
            });
        if (retained_faces[face_index])
            retained_triangles.push_back(mesh.m_topology.triangles()[face_index]);
        if (std::ranges::find(mesh.m_topology.triangles()[face_index], dent_vertex) !=
            mesh.m_topology.triangles()[face_index].end())
            CHECK(retained_faces[face_index]);
    }
    const HalfEdgeMesh topology(mesh.m_vertices.size(), retained_triangles);
    CHECK(topology.boundary_loops().size() == 1);
    const auto &source_topology = mesh.m_topology;
    std::vector<char> reachable(mesh.m_topology.triangles().size());
    std::vector<Index> frontier;
    for (std::size_t face_index = 0; face_index < mesh.m_topology.triangles().size(); ++face_index)
        if (std::ranges::any_of(mesh.m_topology.triangles()[face_index], [&](const Index p_vertex_index) {
                return clearance[p_vertex_index] <= 1e-9;
            }))
        {
            reachable[face_index] = true;
            frontier.push_back(static_cast<Index>(face_index));
        }
    for (std::size_t frontier_index = 0; frontier_index < frontier.size(); ++frontier_index)
        for (std::size_t corner_index = 0; corner_index < 3; ++corner_index)
        {
            const Index neighbor_face =
                source_topology.twin(static_cast<Index>(3 * frontier[frontier_index] + corner_index)) / 3;
            if (!reachable[neighbor_face] && !retained_faces[neighbor_face])
            {
                reachable[neighbor_face] = true;
                frontier.push_back(neighbor_face);
            }
        }
    for (std::size_t face_index = 0; face_index < mesh.m_topology.triangles().size(); ++face_index)
        CHECK(retained_faces[face_index] || reachable[face_index]);
    for (const auto &position : mesh.m_vertices)
        CHECK(std::isfinite(position[0]));
}

/// Checks closed multiway seams through the complete symmetry component.
/// @param[in] p_port_count Number of radial arms and rotation periods.
static void check_multiway_junction(const std::size_t p_port_count)
{
    TriangleMesh mesh;
    const std::size_t sector_count = p_port_count * 4;
    constexpr std::size_t ring_count = 7;
    for (std::size_t ring_index = 0; ring_index < ring_count; ++ring_index)
    {
        const double height = .5 * static_cast<double>(ring_index) - 1.5;
        for (std::size_t sector_index = 0; sector_index < sector_count; ++sector_index)
        {
            const double angle = .07 + 2. * std::numbers::pi * sector_index / sector_count;
            const double radius = (sector_index % 4 == 0 ? .4 : 1.5) * (1. - .1 * height * height);
            mesh.m_vertices.push_back({radius * std::cos(angle), radius * std::sin(angle), height});
        }
    }
    const Index bottom_pole = static_cast<Index>(mesh.m_vertices.size());
    const Index top_pole = bottom_pole + 1;
    mesh.m_vertices.push_back({0., 0., -2.});
    mesh.m_vertices.push_back({0., 0., 2.});
    for (std::size_t sector_index = 0; sector_index < sector_count; ++sector_index)
    {
        const Index current = static_cast<Index>(sector_index);
        const Index following = static_cast<Index>((sector_index + 1) % sector_count);
        mesh.m_topology.append_faces(std::array<Triangle, 1>{Triangle{bottom_pole, following, current}}, mesh.m_vertices.size());
        const Index top_offset = static_cast<Index>((ring_count - 1) * sector_count);
        mesh.m_topology.append_faces(std::array<Triangle, 1>{Triangle{top_pole, top_offset + current, top_offset + following}}, mesh.m_vertices.size());
        for (std::size_t ring_index = 0; ring_index + 1 < ring_count; ++ring_index)
        {
            const Index lower_offset = static_cast<Index>(ring_index * sector_count);
            const Index upper_offset = static_cast<Index>((ring_index + 1) * sector_count);
            mesh.m_topology.append_faces(std::array<Triangle, 1>{Triangle{lower_offset + current, lower_offset + following, upper_offset + following}}, mesh.m_vertices.size());
            mesh.m_topology.append_faces(std::array<Triangle, 1>{Triangle{lower_offset + current, upper_offset + following, upper_offset + current}}, mesh.m_vertices.size());
        }
    }
    SurfaceSnapshot snapshot;
    snapshot.m_control_mesh = mesh;
    const double rotation_angle = 2. * std::numbers::pi / p_port_count;
    const AffineTransform rotation{std::cos(rotation_angle),
                                   -std::sin(rotation_angle),
                                   0.,
                                   0.,
                                   std::sin(rotation_angle),
                                   std::cos(rotation_angle),
                                   0.,
                                   0.,
                                   0.,
                                   0.,
                                   1.,
                                   0.};
    const AffineTransform vertical_mirror{1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1, 0};
    const AffineTransform horizontal_mirror{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, -1, 0};
    const auto result = detail::SurfaceSymmetry{}.build_group(
        snapshot, {{rotation, vertical_mirror, horizontal_mirror}, .25});
    const auto &topology = result.m_mesh.m_topology;
    CHECK(topology.boundary_loops().empty());
    CHECK(result.m_mesh.m_topology.triangles().size() + 4 == 2 * result.m_mesh.m_vertices.size());
    CHECK(result.m_correspondence.m_transforms.size() == 4 * p_port_count);
    CHECK(snapshot.m_control_mesh.m_vertices == mesh.m_vertices);
    for (const auto &triangle : result.m_mesh.m_topology.triangles())
    {
        const auto &first = result.m_mesh.m_vertices[triangle[0]];
        const auto &second = result.m_mesh.m_vertices[triangle[1]];
        const auto &third = result.m_mesh.m_vertices[triangle[2]];
        const Point3 first_edge{second[0] - first[0], second[1] - first[1], second[2] - first[2]};
        const Point3 second_edge{third[0] - first[0], third[1] - first[1], third[2] - first[2]};
        const Point3 normal{first_edge[1] * second_edge[2] - first_edge[2] * second_edge[1],
                            first_edge[2] * second_edge[0] - first_edge[0] * second_edge[2],
                            first_edge[0] * second_edge[1] - first_edge[1] * second_edge[0]};
        CHECK(dot_product(normal, normal) > 1e-20);
    }
}

/// Extends one triangular tube per sector across the next radial half-plane.
/// The tips form separate components of the all-cut mesh.
/// @param[in] p_copies Number of rotation sectors.
static void check_crossing_branches(const Index p_copies)
{
    constexpr Index sectors = 36;
    auto mesh = waisted_mesh(5, sectors);
    auto &points = mesh.m_vertices;
    std::vector<Index> removed;
    std::vector<Triangle> added;
    std::vector<Index> tips;
    const auto faces = mesh.m_topology.triangles();
    const auto original_count = points.size();
    for (Index copy = 0; copy < p_copies; ++copy)
    {
        const Index sector = copy * sectors / p_copies;
        const Index base = 1 + 2 * sectors + sector;
        Triangle ring{base, base + sectors, base + sectors + 1};
        const auto face = std::ranges::find(faces, ring);
        CHECK(face != faces.end());
        removed.push_back(static_cast<Index>(face - faces.begin()));
        for (Index step = 0; step <= sectors / (2 * p_copies) + 2; ++step)
        {
            const double angle = 2. * std::numbers::pi * (sector + step) / sectors;
            const double radius = step == 0 ? 1.25 : 2.5;
            const Triangle next{static_cast<Index>(points.size()), static_cast<Index>(points.size() + 1),
                                static_cast<Index>(points.size() + 2)};
            for (const auto &offset : std::array<Point2, 3>{{{-.12, .1}, {0., -.16}, {.12, .1}}})
            {
                const double direction = angle + std::min(1., step * .5) * std::numbers::pi / 2.;
                points.push_back({radius * std::cos(angle) - offset[0] * std::sin(direction),
                                  radius * std::sin(angle) + offset[0] * std::cos(direction), offset[1] - .2});
            }
            for (Index corner = 0; corner < 3; ++corner)
            {
                const auto following = (corner + 1) % 3;
                added.push_back({ring[corner], ring[following], next[corner]});
                added.push_back({ring[following], next[following], next[corner]});
            }
            ring = next;
        }
        added.push_back(ring);
        tips.push_back(ring[0]);
    }
    mesh.m_topology.append_faces({}, points.size());
    mesh.m_topology.replace_cavity(removed, added);
    SurfaceSnapshot source;
    source.m_control_mesh = std::move(mesh);
    const auto &vertices = source.m_control_mesh.m_vertices;
    const auto rotation = utils::symmetry_rotation_axis(2, {}, p_copies);
    for (Index copy = 0; copy < p_copies; ++copy)
    {
        const double angle = 2. * std::numbers::pi * copy / p_copies;
        const SymmetryGroup options{{rotation}, .14, tips, {std::cos(angle), std::sin(angle), 0.}};
        const auto result = detail::SurfaceSymmetry{}.build_group(source, options);
        const auto &mapping = result.m_correspondence;
        CHECK(mapping.m_fixed_count == p_copies);
        CHECK(result.m_mesh.m_vertices.front() == vertices[tips[copy]]);
        // Every site on the attached arm survives, including the ring on the
        // cancelled plane. No tip of the previous sector belongs to this copy.
        const auto arm_size = (vertices.size() - original_count) / p_copies;
        const auto start = original_count + copy * arm_size;
        std::set<Point3> primaries;
        for (const auto &relation : mapping.m_relations)
            if (relation[2] == 0)
                primaries.insert(result.m_mesh.m_vertices[relation[0]]);
        for (std::size_t vertex = original_count; vertex < vertices.size(); ++vertex)
            CHECK(primaries.contains(vertices[vertex]) == (vertex >= start && vertex < start + arm_size));
        CHECK(result.m_mesh.m_topology.boundary_loops().empty());
        detail::SurfaceSymmetry::validate_seams(result.m_mesh, 0);
    }
}

/// Checks deterministic simultaneous solves through the same stateless symmetry component.
static void check_parallel_networks()
{
    SurfaceSnapshot snapshot;
    snapshot.m_control_mesh = waisted_mesh(7, 24);
    const AffineTransform mirror{-1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
    const AffineTransform rotation{0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0};
    const SymmetryGroup options{{mirror, rotation}, .35};
    const detail::SurfaceSymmetry symmetry;
    const auto expected = symmetry.build_group(snapshot, options);
    auto first_future =
        std::async(std::launch::async, [&]() { return symmetry.build_group(snapshot, options); });
    auto second_future =
        std::async(std::launch::async, [&]() { return symmetry.build_group(snapshot, options); });
    for (const auto &result : {first_future.get(), second_future.get()})
    {
        CHECK(result.m_mesh.m_vertices == expected.m_mesh.m_vertices);
        CHECK(std::ranges::equal(result.m_mesh.m_topology.triangles(), expected.m_mesh.m_topology.triangles()));
        CHECK(result.m_correspondence.m_relations == expected.m_correspondence.m_relations);
        CHECK(result.m_correspondence.m_transforms == expected.m_correspondence.m_transforms);
    }
}

/// Exercises cutting connectivity, multiway pole junctions and paired seam strips.
int main()
{
    check_mirror_sample_spacing();
    check_interior_dent();
    for (const Index copies : {2, 3, 4, 6})
        check_crossing_branches(copies);
    for (const std::size_t port_count : {3, 4, 6})
        check_multiway_junction(port_count);
    check_parallel_networks();
}
