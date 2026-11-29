#pragma once

#include "types/coordinates.h"

#include <cstddef>
#include <span>
#include <vector>

namespace cpgeo
{
    // Oriented triangle topology. Half-edge 3*f+i leaves corner i of input face f.
    // Boundary half-edges have no twin. Edge queries require a valid half-edge index.
    class HalfEdgeMesh
    {
    public:
        static constexpr Index invalid = -1;

        /// Builds half-edge connectivity, preserving vertex indices and face winding.
        ///
        /// @param[in] vertex_count Number of vertices, including isolated vertices.
        /// @param[in] triangles Oriented faces in input order, transferred into the mesh.
        /// @throws std::invalid_argument Invalid indices, degenerate or duplicate faces,
        ///     inconsistent winding, or a nonmanifold edge or vertex.
        /// @throws std::length_error The vertex or half-edge index range exceeds capacity.
        HalfEdgeMesh(std::size_t vertex_count, std::vector<Triangle> triangles);

        /// Borrows the current oriented faces in input face order.
        /// @return A view valid for the lifetime of the mesh or until assignment.
        [[nodiscard]] std::span<const Triangle> triangles() const noexcept;

        /// Counts all vertices, including isolated vertices.
        /// @return The size of the original vertex index range.
        [[nodiscard]] std::size_t vertex_count() const noexcept;

        /// Locates the start of a vertex fan, preferring its outgoing boundary edge.
        /// @param[in] vertex Original vertex index.
        /// @return An outgoing half-edge, or invalid for an isolated vertex.
        [[nodiscard]] Index outgoing(Index vertex) const;

        /// Reads the start vertex of a half-edge.
        /// @param[in] edge Half-edge index.
        /// @return Original vertex index.
        [[nodiscard]] Index origin(Index edge) const;

        /// Advances along the oriented face.
        /// @param[in] edge Half-edge index.
        /// @return The next half-edge on the same triangle.
        [[nodiscard]] static Index next(Index edge) noexcept;

        /// Crosses an edge to its other incident face.
        /// @param[in] edge Half-edge index.
        /// @return The oppositely directed half-edge, or invalid at the boundary.
        [[nodiscard]] Index twin(Index edge) const;

        /// Traces each boundary in incident face winding order.
        /// @return Vertex index loops with each loop vertex listed once.
        [[nodiscard]] std::vector<std::vector<Index>> boundary_loops() const;

        /// Replaces an interior diagonal, preserving face indices and winding.
        /// @param[in] edge Half-edge of the diagonal selected by the caller's geometry test.
        /// @return True on success. A boundary or an existing opposite diagonal yields false.
        [[nodiscard]] bool flip_edge(Index edge);

    private:
        std::vector<Triangle> triangles_;
        std::vector<Index> twins_;
        std::vector<Index> outgoing_;
    };
} // namespace cpgeo
