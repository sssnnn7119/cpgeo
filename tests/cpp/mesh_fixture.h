#pragma once

#include "check.h"
#include "cpgeo/cpgeo.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <numbers>

namespace fixture
{
    using namespace cpgeo;

    /// Builds a closed surface of revolution for nonconvex reconstruction tests.
    ///
    /// @param[in] p_rings Number of interior latitude rings.
    /// @param[in] p_sectors Number of vertices around each interior ring.
    /// @return A triangulated control mesh with a narrow waist.
    inline TriangleMesh waisted_mesh(int p_rings = 5, int p_sectors = 12)
    {
        TriangleMesh mesh;
        mesh.m_vertices.push_back({0, 0, 2});
        const auto index = [p_sectors](int p_ring, int p_sector) {
            return static_cast<Index>(1 + p_ring * p_sectors + p_sector % p_sectors);
        };
        for (int ring = 0; ring < p_rings; ++ring) {
            const double polar_angle = std::numbers::pi * (ring + 1) / (p_rings + 1);
            const double unit_height = std::cos(polar_angle);
            const double radius = std::sin(polar_angle) * (0.65 + unit_height * unit_height);
            for (int sector = 0; sector < p_sectors; ++sector) {
                const double azimuth_angle = 2 * std::numbers::pi * sector / p_sectors;
                mesh.m_vertices.push_back(
                    {radius * std::cos(azimuth_angle), radius * std::sin(azimuth_angle), 2 * unit_height});
            }
        }
        const auto south = static_cast<Index>(mesh.m_vertices.size());
        mesh.m_vertices.push_back({0, 0, -2});
        for (int sector_index = 0; sector_index < p_sectors; ++sector_index) {
            mesh.m_topology.append_faces(std::array<Triangle, 1>{Triangle{0, index(0, sector_index), index(0, sector_index + 1)}}, mesh.m_vertices.size());
            for (int ring_index = 0; ring_index + 1 < p_rings; ++ring_index) {
                mesh.m_topology.append_faces(std::array<Triangle, 1>{Triangle{index(ring_index, sector_index), index(ring_index + 1, sector_index),
                                          index(ring_index + 1, sector_index + 1)}}, mesh.m_vertices.size());
                mesh.m_topology.append_faces(std::array<Triangle, 1>{Triangle{index(ring_index, sector_index),
                                          index(ring_index + 1, sector_index + 1),
                                          index(ring_index, sector_index + 1)}}, mesh.m_vertices.size());
            }
            mesh.m_topology.append_faces(std::array<Triangle, 1>{Triangle{index(p_rings-1,sector_index), south, index(p_rings-1,sector_index+1)}}, mesh.m_vertices.size());
        }
        return mesh;
    }

    /// Exposes the vertex and triangle arrays of a fixture.
    ///
    /// @param[in] p_mesh Triangle mesh in physical space.
    /// @return A borrowed view valid for the lifetime of the underlying storage.
    inline MeshView view(const TriangleMesh &p_mesh) { return {p_mesh.m_vertices, p_mesh.m_topology}; }

    /// Computes the Euclidean inner product.
    ///
    /// @param[in] p_first_vector First three-dimensional vector.
    /// @param[in] p_second_vector Second three-dimensional vector.
    /// @return The sum of the componentwise products.
    inline double dot_product(const Point3 &p_first_vector, const Point3 &p_second_vector)
    {
        return p_first_vector[0] * p_second_vector[0] + p_first_vector[1] * p_second_vector[1] +
               p_first_vector[2] * p_second_vector[2];
    }

    /// Computes the oriented scalar triple product.
    ///
    /// @param[in] p_first_vertex First three-dimensional vector.
    /// @param[in] p_second_vertex Second three-dimensional vector.
    /// @param[in] p_third_vertex Third three-dimensional vector.
    /// @return The determinant with a, b, and c as its three vectors.
    inline double determinant(const Point3 &p_first_vertex, const Point3 &p_second_vertex,
                              const Point3 &p_third_vertex)
    {
        return p_first_vertex[0] * (p_second_vertex[1] * p_third_vertex[2] - p_second_vertex[2] * p_third_vertex[1]) +
               p_first_vertex[1] * (p_second_vertex[2] * p_third_vertex[0] - p_second_vertex[0] * p_third_vertex[2]) +
               p_first_vertex[2] * (p_second_vertex[0] * p_third_vertex[1] - p_second_vertex[1] * p_third_vertex[0]);
    }

    /// Integrates signed tetrahedral contributions over the triangles.
    ///
    /// @param[in] p_mesh Consistently oriented, closed triangle mesh in the coordinates being
    ///     measured.
    /// @return The enclosed volume with sign determined by face winding.
    inline double signed_volume(MeshView p_mesh)
    {
        double sum = 0;
        for (const auto &triangle : p_mesh.m_topology.triangles())
            sum +=
                determinant(p_mesh.m_vertices[triangle[0]], p_mesh.m_vertices[triangle[1]], p_mesh.m_vertices[triangle[2]]);
        return sum / 6;
    }

    /// Checks unit radii, positive face winding, paired edges, and single coverage of the
    /// sphere.
    ///
    /// @param[in] p_mesh Unit-sphere mesh expected to cover the sphere once with outward winding.
    inline void check_reference_mesh(MeshView p_mesh)
    {
        CHECK(!p_mesh.m_vertices.empty() && !p_mesh.m_topology.triangles().empty());
        for (const auto &reference_vertex : p_mesh.m_vertices)
            CHECK(std::abs(dot_product(reference_vertex, reference_vertex) - 1) < 1e-10);
        double area = 0;
        std::map<std::pair<Index, Index>, int> directed;
        for (const auto &triangle : p_mesh.m_topology.triangles()) {
            for (const auto vertex_index : triangle)
                CHECK(vertex_index >= 0 && static_cast<std::size_t>(vertex_index) < p_mesh.m_vertices.size());
            const auto &first_vertex = p_mesh.m_vertices[triangle[0]], &second_vertex = p_mesh.m_vertices[triangle[1]],
                       &third_vertex = p_mesh.m_vertices[triangle[2]];
            // Subtract the common origin before taking the cross product on tiny polar faces.
            Point3 first_edge{}, second_edge{};
            for (std::size_t axis = 0; axis < first_vertex.size(); ++axis) {
                first_edge[axis] = second_vertex[axis] - first_vertex[axis];
                second_edge[axis] = third_vertex[axis] - first_vertex[axis];
            }
            const double signed_determinant = determinant(first_vertex, first_edge, second_edge);
            CHECK(signed_determinant > 0);
            area += 2 * std::atan2(signed_determinant, 1 + dot_product(first_vertex, second_vertex) +
                                                           dot_product(second_vertex, third_vertex) +
                                                           dot_product(third_vertex, first_vertex));
            for (int corner_index = 0; corner_index < 3; ++corner_index)
                ++directed[{triangle[corner_index], triangle[(corner_index + 1) % 3]}];
        }
        for (const auto &[edge, count] : directed) {
            CHECK(count == 1);
            CHECK(directed.contains({edge.second, edge.first}));
        }
        CHECK(std::abs(area - 4 * std::numbers::pi) < 1e-8);
    }

    /// Checks that corresponding coordinates in both point arrays agree within the absolute
    /// tolerance.
    ///
    /// @param[in] p_actual Computed points in query order.
    /// @param[in] p_expected Expected physical positions in the same order.
    /// @param[in] p_tolerance Maximum absolute difference allowed per coordinate.
    inline void check_points(std::span<const Point3> p_actual, std::span<const Point3> p_expected,
                             const double p_tolerance)
    {
        CHECK(p_actual.size() == p_expected.size());
        for (std::size_t vertex_index = 0; vertex_index < p_actual.size(); ++vertex_index)
            for (int axis = 0; axis < 3; ++axis)
                CHECK(std::abs(p_actual[vertex_index][axis] - p_expected[vertex_index][axis]) <= p_tolerance);
    }
}
