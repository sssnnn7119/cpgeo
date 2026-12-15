#pragma once

#include "types/edge_flip_candidate.h"

#include <cstddef>
#include <span>
#include <stdexcept>
#include <array>
#include <vector>

namespace cpgeo
{
    // Oriented triangle topology. Half-edge 3*f+i leaves corner i of input face f.
    // Boundary half-edges have no twin. Edge queries require a valid half-edge index.
    class HalfEdgeMesh
    {
    public:
        static constexpr Index m_invalid = -1;

        /// Creates an empty topology with no vertices or faces.
        HalfEdgeMesh() = default;

        /// Builds half-edge connectivity, preserving vertex indices and face winding.
        ///
        /// @param[in] p_vertex_count Number of vertices, including isolated vertices.
        /// @param[in] p_triangles Oriented faces in input order, transferred into the mesh.
        /// @throws std::invalid_argument Invalid indices, degenerate or duplicate faces,
        ///     inconsistent winding, or a nonmanifold edge or vertex.
        /// @throws std::length_error The vertex or half-edge index range exceeds capacity.
        HalfEdgeMesh(std::size_t p_vertex_count, std::vector<Triangle> p_triangles);

        /// Validates staged edits and prepares immutable adjacency for concurrent readers.
        /// Call under exclusive ownership before publishing an edited mesh to worker threads.
        /// @throws std::invalid_argument Invalid winding or a nonmanifold edge or vertex.
        void validate() const;

        /// Appends candidate faces while preserving existing face indices.
        /// Structural edits invalidate cached adjacency; validate or the first adjacency query
        /// rebuilds it once for the completed edit batch.
        /// @param[in] p_triangles New oriented faces borrowed for this edit.
        /// @param[in] p_vertex_count Updated vertex range; zero retains the current range.
        void append_faces(std::span<const Triangle> p_triangles, std::size_t p_vertex_count = 0);

        /// Replaces equal-sized face slots and invalidates cached adjacency.
        /// @param[in] p_face_indices Existing face slots replaced by this edit.
        /// @param[in] p_triangles Replacement faces in matching slot order.
        void replace_faces(std::span<const Index> p_face_indices, std::span<const Triangle> p_triangles);

        /// Removes selected faces and appends a new cavity triangulation in one edit.
        /// @param[in] p_removed_faces Existing face indices removed by the edit.
        /// @param[in] p_triangles New cavity faces appended after retained faces.
        void replace_cavity(std::span<const Index> p_removed_faces, std::span<const Triangle> p_triangles);

        /// Relabels vertices without changing face slots or half-edge adjacency.
        /// @param[in] p_vertex_indices Old-to-new vertex indices, including isolated vertices.
        /// @param[in] p_vertex_count Updated size of the vertex index range.
        void remap_vertices(std::span<const Index> p_vertex_indices, std::size_t p_vertex_count);

        /// Reverses every face while retaining the face order and vertex indices.
        void reverse_winding();

        /// Applies independent edge splits and collapses followed by vertex compaction.
        /// @param[in] p_split_edges Rows contain first endpoint, second endpoint and inserted vertex.
        /// @param[in] p_collapses Old vertex to retained vertex, or m_invalid for an unchanged vertex.
        /// @param[in] p_vertex_indices Expanded old-to-new compact vertex numbering.
        /// @param[in] p_vertex_count Compacted vertex range.
        void remesh_edges(std::span<const std::array<Index, 3>> p_split_edges,
                          std::span<const Index> p_collapses, std::span<const Index> p_vertex_indices,
                          std::size_t p_vertex_count);

        /// Borrows the current oriented faces in input face order.
        /// @return A zero-copy view valid until the next topology edit, assignment or destruction.
        [[nodiscard]] std::span<const Triangle> triangles() const noexcept;

        /// Counts all vertices, including isolated vertices.
        /// @return The size of the original vertex index range.
        [[nodiscard]] std::size_t vertex_count() const noexcept;

        /// Locates the start of a vertex fan, preferring its outgoing boundary edge.
        /// @param[in] p_vertex Original vertex index.
        /// @return An outgoing half-edge, or m_invalid for an isolated vertex.
        [[nodiscard]] Index outgoing(Index p_vertex) const;

        /// Reads the start vertex of a half-edge.
        /// @param[in] p_edge Half-edge index.
        /// @return Original vertex index.
        [[nodiscard]] Index origin(Index p_edge) const;

        /// Advances along the oriented face.
        /// @param[in] p_edge Half-edge index.
        /// @return The next half-edge on the same triangle.
        [[nodiscard]] static Index next(Index p_edge) noexcept;

        /// Crosses an edge to its other incident face.
        /// @param[in] p_edge Half-edge index.
        /// @return The oppositely directed half-edge, or m_invalid at the boundary.
        [[nodiscard]] Index twin(Index p_edge) const;

        /// Visits the outgoing half-edges around a closed vertex, starting at outgoing(p_vertex).
        /// @param[in] p_vertex Center vertex. An isolated vertex has an empty fan.
        /// @param[in] p_visit Callback receiving each outgoing half-edge in order.
        /// @param[in] p_reverse Cross the preceding face edge instead of the outgoing edge.
        /// @throws std::invalid_argument The fan reaches a boundary.
        template <class Visitor>
        void visit_closed_fan(const Index p_vertex, const Visitor &p_visit, const bool p_reverse = false) const
        {
            const Index first_edge = outgoing(p_vertex);
            if (first_edge == m_invalid)
                return;
            Index edge = first_edge;
            do
            {
                p_visit(edge);
                const Index opposite = twin(p_reverse ? next(next(edge)) : edge);
                if (opposite == m_invalid)
                    throw std::invalid_argument("Vertex fan requires a closed mesh");
                edge = p_reverse ? opposite : next(opposite);
            } while (edge != first_edge);
        }

        /// Reads the two faces on an interior diagonal and their oriented replacements.
        /// @param[in] p_edge Interior half-edge indexing the first face.
        /// @return Face pairs ordered from the selected half-edge and its twin.
        /// @throws std::invalid_argument The selected half-edge lies on a boundary.
        [[nodiscard]] EdgeFlipCandidate edge_flip_candidate(Index p_edge) const;

        /// Traces each boundary in incident face winding order.
        /// @return Vertex index loops with each loop vertex listed once.
        [[nodiscard]] std::vector<std::vector<Index>> boundary_loops() const;

        /// Replaces an interior diagonal, preserving face indices and winding.
        /// @param[in] p_edge Half-edge of the diagonal selected by the caller's geometry test.
        /// @return True on success. A boundary or an existing opposite diagonal yields false.
        [[nodiscard]] bool flip_edge(Index p_edge);

        /// Commits an oriented candidate previously read from this topology.
        /// @param[in] p_candidate Candidate returned by edge_flip_candidate().
        /// @return True on success, false for changed face slots or an occupied diagonal.
        [[nodiscard]] bool flip_edge(const EdgeFlipCandidate &p_candidate);

    private:
        /// Refreshes cached twins and outgoing edges after a structural edit.
        void ensure_connectivity() const;

        std::size_t m_vertex_count = 0;
        std::vector<Triangle> m_triangles;
        mutable std::vector<Index> m_twins;
        mutable std::vector<Index> m_outgoing;
        mutable bool m_connectivity_dirty = false;
    };
} // namespace cpgeo
