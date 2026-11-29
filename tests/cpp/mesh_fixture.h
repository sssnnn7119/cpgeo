#pragma once

#include "check.h"
#include "surface.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <numbers>

namespace fixture
{
    using namespace cpgeo;

    /// Builds a closed surface of revolution for nonconvex reconstruction tests.
    ///
    /// @param[in] rings Number of interior latitude rings.
    /// @param[in] sectors Number of vertices around each interior ring.
    /// @return A triangulated control mesh with a narrow waist.
    inline TriangleMesh waisted_mesh(int rings = 5, int sectors = 12)
    {
        TriangleMesh mesh;
        mesh.vertices.push_back({0, 0, 2});
        const auto index = [sectors](int ring, int sector) {
            return static_cast<Index>(1 + ring * sectors + sector % sectors);
        };
        for (int ring = 0; ring < rings; ++ring) {
            const double theta = std::numbers::pi * (ring + 1) / (rings + 1);
            const double z = std::cos(theta);
            const double radius = std::sin(theta) * (0.65 + z * z);
            for (int sector = 0; sector < sectors; ++sector) {
                const double phi = 2 * std::numbers::pi * sector / sectors;
                mesh.vertices.push_back({radius * std::cos(phi), radius * std::sin(phi), 2 * z});
            }
        }
        const auto south = static_cast<Index>(mesh.vertices.size());
        mesh.vertices.push_back({0, 0, -2});
        for (int s = 0; s < sectors; ++s) {
            mesh.triangles.push_back({0, index(0, s), index(0, s + 1)});
            for (int r = 0; r + 1 < rings; ++r) {
                mesh.triangles.push_back({index(r,s), index(r+1,s), index(r+1,s+1)});
                mesh.triangles.push_back({index(r,s), index(r+1,s+1), index(r,s+1)});
            }
            mesh.triangles.push_back({index(rings-1,s), south, index(rings-1,s+1)});
        }
        return mesh;
    }

    /// Exposes the vertex and triangle arrays of a fixture.
    ///
    /// @param[in] mesh Triangle mesh in physical space.
    /// @return A borrowed view valid for the lifetime of the underlying storage.
    inline MeshView view(const TriangleMesh &mesh) { return {mesh.vertices, mesh.triangles}; }

    /// Computes the Euclidean inner product.
    ///
    /// @param[in] a First three-dimensional vector.
    /// @param[in] b Second three-dimensional vector.
    /// @return The sum of the componentwise products.
    inline double dot(const Point3 &a, const Point3 &b)
    {
        return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
    }

    /// Computes the oriented scalar triple product.
    ///
    /// @param[in] a First three-dimensional vector.
    /// @param[in] b Second three-dimensional vector.
    /// @param[in] c Third three-dimensional vector.
    /// @return The determinant with a, b, and c as its three vectors.
    inline double determinant(const Point3 &a, const Point3 &b, const Point3 &c)
    {
        return a[0]*(b[1]*c[2]-b[2]*c[1]) + a[1]*(b[2]*c[0]-b[0]*c[2])
             + a[2]*(b[0]*c[1]-b[1]*c[0]);
    }

    /// Integrates signed tetrahedral contributions over the triangles.
    ///
    /// @param[in] mesh Consistently oriented, closed triangle mesh in the coordinates being
    ///     measured.
    /// @return The enclosed volume with sign determined by face winding.
    inline double signed_volume(MeshView mesh)
    {
        double sum = 0;
        for (const auto &t : mesh.triangles)
            sum += determinant(mesh.vertices[t[0]], mesh.vertices[t[1]], mesh.vertices[t[2]]);
        return sum / 6;
    }

    /// Checks unit radii, positive face winding, paired edges, and single coverage of the
    /// sphere.
    ///
    /// @param[in] mesh Unit-sphere mesh expected to cover the sphere once with outward winding.
    inline void check_reference_mesh(MeshView mesh)
    {
        CHECK(!mesh.vertices.empty() && !mesh.triangles.empty());
        for (const auto &p : mesh.vertices) CHECK(std::abs(dot(p, p) - 1) < 1e-10);
        double area = 0;
        std::map<std::pair<Index, Index>, int> directed;
        for (const auto &t : mesh.triangles) {
            for (const auto i : t) CHECK(i >= 0 && static_cast<std::size_t>(i) < mesh.vertices.size());
            const auto &a = mesh.vertices[t[0]], &b = mesh.vertices[t[1]], &c = mesh.vertices[t[2]];
            const double det = determinant(a, b, c);
            CHECK(det > 0);
            area += 2 * std::atan2(det, 1 + dot(a,b) + dot(b,c) + dot(c,a));
            for (int k = 0; k < 3; ++k) ++directed[{t[k], t[(k+1)%3]}];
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
    /// @param[in] actual Computed points in query order.
    /// @param[in] expected Expected physical positions in the same order.
    /// @param[in] tolerance Maximum absolute difference allowed per coordinate.
    inline void check_points(std::span<const Point3> actual, std::span<const Point3> expected,
                             const double tolerance)
    {
        CHECK(actual.size() == expected.size());
        for (std::size_t i = 0; i < actual.size(); ++i)
            for (int axis = 0; axis < 3; ++axis)
                CHECK(std::abs(actual[i][axis] - expected[i][axis]) <= tolerance);
    }
}
