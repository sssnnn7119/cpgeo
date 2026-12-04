#include "half_edge_mesh.h"

#include <limits>
#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace cpgeo
{
    HalfEdgeMesh::HalfEdgeMesh(const std::size_t p_vertex_count, std::vector<Triangle> p_triangles)
        : m_vertex_count(p_vertex_count), m_triangles(std::move(p_triangles)), m_connectivity_dirty(true)
    {
        ensure_connectivity();
    }

    void HalfEdgeMesh::ensure_connectivity() const
    {
        if (!m_connectivity_dirty)
            return;
        constexpr auto limit = static_cast<std::size_t>(std::numeric_limits<Index>::max());
        if (m_vertex_count > limit || m_triangles.size() > limit / 3)
            throw std::length_error("Half-edge mesh exceeds the index range");
        std::vector<Index> outgoing_edges(m_vertex_count, m_invalid);
        std::vector<Index> twins(m_triangles.size() * 3, m_invalid);
        std::vector<std::size_t> face_counts(m_vertex_count);
        std::unordered_map<std::uint64_t, Index> first_edge;
        first_edge.reserve(m_triangles.size() * 2);

        for (Index edge = 0; static_cast<std::size_t>(edge) < twins.size(); ++edge)
        {
            // start point
            const Index origin_vertex = origin(edge);
            // end point
            const Index destination_vertex = origin(next(edge));

            if (origin_vertex < 0 || destination_vertex < 0 ||
                static_cast<std::size_t>(origin_vertex) >= m_vertex_count ||
                static_cast<std::size_t>(destination_vertex) >= m_vertex_count ||
                origin_vertex == destination_vertex)
                throw std::invalid_argument("Invalid triangle vertex indices");

            // using the lower and upper vertex indices as a key ensures that the edge is undirected
            const auto lower_vertex = static_cast<std::uint64_t>(
                origin_vertex < destination_vertex ? origin_vertex : destination_vertex);
            const auto upper_vertex = static_cast<std::uint64_t>(
                origin_vertex < destination_vertex ? destination_vertex : origin_vertex);
            const auto [entry, inserted] = first_edge.emplace((lower_vertex << 32) | upper_vertex, edge);

            // if the edge was already inserted, check for a nonmanifold edge or inconsistent winding
            if (!inserted)
            {
                const Index other = entry->second;
                if (twins[other] != m_invalid || origin(other) == origin_vertex)
                    throw std::invalid_argument("Nonmanifold edge or inconsistent winding");
                if (origin(next(next(other))) == origin(next(next(edge))))
                    throw std::invalid_argument("Duplicate triangle");
                twins[other] = edge;
                twins[edge] = other;
            }
            outgoing_edges[origin_vertex] = edge;
            ++face_counts[origin_vertex];
        }

        // ensure that each vertex fan is connected, starting from the outgoing boundary edge if present
        for (Index edge = 0; static_cast<std::size_t>(edge) < twins.size(); ++edge)
            if (twins[edge] == m_invalid)
                outgoing_edges[origin(edge)] = edge;

        // Starting on the outgoing boundary visits the complete open fan in face order.
        for (std::size_t vertex = 0; vertex < m_vertex_count; ++vertex)
        {
            const Index start = outgoing_edges[vertex];
            Index edge = start;
            std::size_t visited = 0;
            while (edge != m_invalid)
            {
                ++visited;
                edge = twins[next(next(edge))];
                if (edge == start)
                    break;
            }
            if (visited != face_counts[vertex])
                throw std::invalid_argument("Disconnected triangle fan at vertex");
        }
        m_outgoing = std::move(outgoing_edges);
        m_twins = std::move(twins);
        m_connectivity_dirty = false;
    }

    void HalfEdgeMesh::validate() const { ensure_connectivity(); }

    void HalfEdgeMesh::append_faces(const std::span<const Triangle> p_triangles,
                                    const std::size_t p_vertex_count)
    {
        if (p_triangles.empty() && (p_vertex_count == 0 || p_vertex_count == m_vertex_count))
            return;
        const auto limit = static_cast<std::size_t>(std::numeric_limits<Index>::max());
        const std::size_t vertices = p_vertex_count ? p_vertex_count : m_vertex_count;
        if (vertices < m_vertex_count)
            throw std::invalid_argument("Appending faces cannot shrink the vertex range");
        if (vertices > limit || p_triangles.size() > limit / 3 - m_triangles.size())
            throw std::length_error("Half-edge append exceeds the index range");
        for (const auto &triangle : p_triangles)
            for (std::size_t corner = 0; corner < 3; ++corner)
                if (triangle[corner] < 0 || static_cast<std::size_t>(triangle[corner]) >= vertices ||
                    triangle[corner] == triangle[(corner + 1) % 3])
                    throw std::invalid_argument("Invalid appended triangle indices");
        const std::vector<Triangle> inserted(p_triangles.begin(), p_triangles.end());
        m_triangles.insert(m_triangles.end(), inserted.begin(), inserted.end());
        if (p_vertex_count)
            m_vertex_count = p_vertex_count;
        m_connectivity_dirty = true;
    }

    void HalfEdgeMesh::replace_faces(const std::span<const Index> p_face_indices,
                                     const std::span<const Triangle> p_triangles)
    {
        if (p_face_indices.size() != p_triangles.size())
            throw std::invalid_argument("Replacement face counts differ");
        if (std::set<Index>(p_face_indices.begin(), p_face_indices.end()).size() != p_face_indices.size())
            throw std::invalid_argument("Replacement face slots are repeated");
        for (const Index face : p_face_indices)
            if (face < 0 || static_cast<std::size_t>(face) >= m_triangles.size())
                throw std::invalid_argument("Replacement face index is out of range");
        for (const auto &triangle : p_triangles)
            for (std::size_t corner = 0; corner < 3; ++corner)
                if (triangle[corner] < 0 || static_cast<std::size_t>(triangle[corner]) >= m_vertex_count ||
                    triangle[corner] == triangle[(corner + 1) % 3])
                    throw std::invalid_argument("Invalid replacement triangle indices");
        const std::vector<Triangle> replacement(p_triangles.begin(), p_triangles.end());
        for (std::size_t row = 0; row < replacement.size(); ++row)
            m_triangles[p_face_indices[row]] = replacement[row];
        m_connectivity_dirty = true;
    }

    void HalfEdgeMesh::replace_cavity(const std::span<const Index> p_removed_faces,
                                      const std::span<const Triangle> p_triangles)
    {
        const std::set<Index> removed(p_removed_faces.begin(), p_removed_faces.end());
        if (!removed.empty() && (*removed.begin() < 0 ||
            static_cast<std::size_t>(*removed.rbegin()) >= m_triangles.size()))
            throw std::invalid_argument("Removed face index is out of range");
        const auto limit = static_cast<std::size_t>(std::numeric_limits<Index>::max());
        if (p_triangles.size() > limit / 3 - (m_triangles.size() - removed.size()))
            throw std::length_error("Cavity replacement exceeds the index range");
        for (const auto &triangle : p_triangles)
            for (std::size_t corner = 0; corner < 3; ++corner)
                if (triangle[corner] < 0 || static_cast<std::size_t>(triangle[corner]) >= m_vertex_count ||
                    triangle[corner] == triangle[(corner + 1) % 3])
                    throw std::invalid_argument("Invalid cavity triangle indices");
        std::vector<Triangle> updated;
        updated.reserve(m_triangles.size() - removed.size() + p_triangles.size());
        for (std::size_t face = 0; face < m_triangles.size(); ++face)
            if (!removed.contains(static_cast<Index>(face)))
                updated.push_back(m_triangles[face]);
        updated.insert(updated.end(), p_triangles.begin(), p_triangles.end());
        m_triangles = std::move(updated);
        m_connectivity_dirty = true;
    }

    void HalfEdgeMesh::remap_vertices(const std::span<const Index> p_vertex_indices,
                                      const std::size_t p_vertex_count)
    {
        if (p_vertex_indices.size() != m_vertex_count)
            throw std::invalid_argument("Vertex permutation size mismatch: mapping=" +
                std::to_string(p_vertex_indices.size()) + ", topology=" + std::to_string(m_vertex_count));
        if (p_vertex_count > static_cast<std::size_t>(std::numeric_limits<Index>::max()))
            throw std::length_error("Vertex permutation exceeds the index range");
        // A cut region can temporarily contain disconnected fans until its copies are joined.
        // Relabel that staged topology without forcing an intermediate manifold validation.
        std::vector<Index> outgoing(p_vertex_count, m_invalid);
        std::vector<Index> active_edges;
        if (m_connectivity_dirty)
        {
            active_edges.assign(m_vertex_count, m_invalid);
            for (Index edge = 0; static_cast<std::size_t>(edge) < m_triangles.size() * 3; ++edge)
                active_edges.at(origin(edge)) = edge;
        }
        const auto &source_outgoing = m_connectivity_dirty ? active_edges : m_outgoing;
        for (std::size_t vertex = 0; vertex < m_vertex_count; ++vertex)
        {
            const Index destination = p_vertex_indices[vertex];
            if (destination < 0 && source_outgoing[vertex] < 0)
                continue;
            if (destination < 0 || static_cast<std::size_t>(destination) >= p_vertex_count)
                throw std::invalid_argument("Vertex permutation index is out of range");
            if (source_outgoing[vertex] >= 0 && outgoing[destination] >= 0)
                throw std::invalid_argument("Vertex permutation merges active vertices");
            if (source_outgoing[vertex] >= 0)
                outgoing[destination] = source_outgoing[vertex];
        }
        for (auto &triangle : m_triangles)
            for (auto &vertex : triangle)
                vertex = p_vertex_indices[vertex];
        m_outgoing = std::move(outgoing);
        m_vertex_count = p_vertex_count;
    }

    void HalfEdgeMesh::reverse_winding()
    {
        ensure_connectivity();
        const auto reversed_edge = [](const Index p_edge) {
            return p_edge < 0 ? p_edge : 3 * (p_edge / 3) + (p_edge % 3 == 0 ? 0 : 3 - p_edge % 3);
        };
        std::vector<Index> twins(m_twins.size());
        for (Index edge = 0; edge < static_cast<Index>(m_twins.size()); ++edge)
            twins[reversed_edge(edge)] = reversed_edge(m_twins[edge]);
        for (auto &triangle : m_triangles)
            std::swap(triangle[0], triangle[1]);
        m_twins = std::move(twins);
        std::fill(m_outgoing.begin(), m_outgoing.end(), m_invalid);
        for (Index edge = 0; edge < static_cast<Index>(m_twins.size()); ++edge)
            m_outgoing[origin(edge)] = edge;
        for (Index edge = 0; edge < static_cast<Index>(m_twins.size()); ++edge)
            if (m_twins[edge] < 0)
                m_outgoing[origin(edge)] = edge;
    }

    void HalfEdgeMesh::remesh_edges(const std::span<const std::array<Index, 3>> p_split_edges,
                                    const std::span<const Index> p_collapses,
                                    const std::span<const Index> p_vertex_indices,
                                    const std::size_t p_vertex_count)
    {
        const auto limit = static_cast<std::size_t>(std::numeric_limits<Index>::max());
        if (p_vertex_count > limit || p_vertex_indices.size() > limit)
            throw std::length_error("Edge remeshing exceeds the vertex index range");
        if (p_collapses.size() != m_vertex_count || p_vertex_indices.size() < m_vertex_count)
            throw std::invalid_argument("Edge remeshing vertex maps have inconsistent sizes");
        for (const Index destination : p_collapses)
            if (destination < m_invalid ||
                (destination >= 0 && static_cast<std::size_t>(destination) >= m_vertex_count))
                throw std::invalid_argument("Edge collapse target is out of range");
        std::map<std::pair<Index, Index>, Index> midpoints;
        for (const auto &split : p_split_edges)
        {
            if (split[0] < 0 || split[1] < 0 || split[0] == split[1] ||
                static_cast<std::size_t>(split[0]) >= m_vertex_count ||
                static_cast<std::size_t>(split[1]) >= m_vertex_count || split[2] < 0 ||
                static_cast<std::size_t>(split[2]) < m_vertex_count ||
                static_cast<std::size_t>(split[2]) >= p_vertex_indices.size())
                throw std::invalid_argument("Edge split indices are out of range");
            midpoints[std::minmax(split[0], split[1])] = split[2];
        }
        std::vector<Triangle> updated;
        for (auto triangle : m_triangles)
        {
            bool split = false;
            for (std::size_t corner = 0; corner < 3; ++corner)
            {
                const Index first = triangle[corner], second = triangle[(corner + 1) % 3];
                const auto midpoint = midpoints.find(std::minmax(first, second));
                if (midpoint == midpoints.end())
                    continue;
                const Index opposite = triangle[(corner + 2) % 3];
                updated.push_back({first, midpoint->second, opposite});
                updated.push_back({midpoint->second, second, opposite});
                split = true;
                break;
            }
            if (split)
                continue;
            for (auto &vertex : triangle)
                if (p_collapses[vertex] >= 0)
                    vertex = p_collapses[vertex];
            if (triangle[0] != triangle[1] && triangle[1] != triangle[2] && triangle[0] != triangle[2])
                updated.push_back(triangle);
        }
        for (auto &triangle : updated)
            for (auto &vertex : triangle)
            {
                if (p_vertex_indices[vertex] < 0 ||
                    static_cast<std::size_t>(p_vertex_indices[vertex]) >= p_vertex_count)
                    throw std::invalid_argument("Compacted triangle index is out of range");
                vertex = p_vertex_indices[vertex];
            }
        if (updated.size() > limit / 3)
            throw std::length_error("Edge remeshing exceeds the half-edge index range");
        m_triangles = std::move(updated);
        m_vertex_count = p_vertex_count;
        m_connectivity_dirty = true;
    }

    std::span<const Triangle> HalfEdgeMesh::triangles() const noexcept { return m_triangles; }
    std::size_t HalfEdgeMesh::vertex_count() const noexcept { return m_vertex_count; }
    Index HalfEdgeMesh::outgoing(const Index p_vertex) const { ensure_connectivity(); return m_outgoing.at(p_vertex); }
    Index HalfEdgeMesh::origin(const Index p_edge) const { return m_triangles.at(p_edge / 3).at(p_edge % 3); }
    Index HalfEdgeMesh::next(const Index p_edge) noexcept { return p_edge % 3 == 2 ? p_edge - 2 : p_edge + 1; }
    Index HalfEdgeMesh::twin(const Index p_edge) const { ensure_connectivity(); return m_twins.at(p_edge); }

    std::vector<std::vector<Index>> HalfEdgeMesh::boundary_loops() const
    {
        ensure_connectivity();
        std::vector<std::vector<Index>> loops;
        std::vector<bool> visited(vertex_count());
        for (std::size_t vertex = 0; vertex < vertex_count(); ++vertex)
        {
            const Index start = m_outgoing[vertex];
            if (visited[vertex] || start == m_invalid || twin(start) != m_invalid)
                continue;
            auto &loop = loops.emplace_back();
            Index edge = start;
            do
            {
                const Index origin_vertex = origin(edge);
                loop.push_back(origin_vertex);
                visited[origin_vertex] = true;
                edge = m_outgoing[origin(next(edge))];
            } while (edge != start);
        }
        return loops;
    }

    EdgeFlipCandidate HalfEdgeMesh::edge_flip_candidate(const Index p_edge) const
    {
        const Index opposite = twin(p_edge);
        if (opposite == m_invalid)
            throw std::invalid_argument("A flip candidate requires an interior edge");
        const Index start = origin(p_edge), end = origin(opposite);
        const Index first_opposite = origin(next(next(p_edge)));
        const Index second_opposite = origin(next(next(opposite)));
        return {p_edge, opposite,
                {Triangle{start, end, first_opposite}, Triangle{end, start, second_opposite}},
                {Triangle{first_opposite, second_opposite, end}, Triangle{second_opposite, first_opposite, start}}};
    }

    bool HalfEdgeMesh::flip_edge(const Index p_edge)
    {
        return twin(p_edge) != m_invalid && flip_edge(edge_flip_candidate(p_edge));
    }

    bool HalfEdgeMesh::flip_edge(const EdgeFlipCandidate &p_candidate)
    {
        const Index edge = p_candidate.m_half_edge, other = p_candidate.m_twin;
        if (edge < 0 || static_cast<std::size_t>(edge / 3) >= m_triangles.size() || twin(edge) != other ||
            other == m_invalid)
            return false;
        const std::array<Index, 3> first_edges{edge, next(edge), next(next(edge))};
        const std::array<Index, 3> second_edges{other, next(other), next(next(other))};
        for (std::size_t corner = 0; corner < 3; ++corner)
            if (origin(first_edges[corner]) != p_candidate.m_original_faces[0][corner] ||
                origin(second_edges[corner]) != p_candidate.m_original_faces[1][corner])
                return false;

        const auto &[origin_vertex, destination_vertex, first_opposite_vertex] = p_candidate.m_original_faces[0];
        const Index second_opposite_vertex = p_candidate.m_original_faces[1][2];
        const Index destination_to_first_opposite = first_edges[1], first_opposite_to_origin = first_edges[2];
        const Index origin_to_second_opposite = second_edges[1], second_opposite_to_destination = second_edges[2];
        const Index start = m_outgoing[first_opposite_vertex];
        Index cursor = start;
        do
        {
            if (origin(next(cursor)) == second_opposite_vertex ||
                origin(next(next(cursor))) == second_opposite_vertex)
                return false;
            cursor = twin(next(next(cursor)));
        } while (cursor != m_invalid && cursor != start);

        const Index destination_to_first_twin = twin(destination_to_first_opposite),
                    second_to_destination_twin = twin(second_opposite_to_destination);
        for (std::size_t corner = 0; corner < 3; ++corner)
        {
            m_triangles[edge / 3][first_edges[corner] % 3] = p_candidate.m_replacement_faces[0][corner];
            m_triangles[other / 3][second_edges[corner] % 3] = p_candidate.m_replacement_faces[1][corner];
        }
        const Index first_to_origin_twin = twin(first_opposite_to_origin),
                    origin_to_second_twin = twin(origin_to_second_opposite);
        // Reconnect each perimeter half-edge to its original neighbor across the quadrilateral.
        const std::array<std::pair<Index, Index>, 4> perimeter{
            {{first_opposite_to_origin, destination_to_first_twin},
             {origin_to_second_opposite, first_to_origin_twin},
             {second_opposite_to_destination, origin_to_second_twin},
             {destination_to_first_opposite, second_to_destination_twin}}};
        for (const auto &[slot, opposite] : perimeter)
        {
            m_twins[slot] = opposite;
            if (opposite != m_invalid)
                m_twins[opposite] = slot;
        }
        if (m_outgoing[origin_vertex] == edge || m_outgoing[origin_vertex] == origin_to_second_opposite)
            m_outgoing[origin_vertex] = second_opposite_to_destination;
        if (m_outgoing[destination_vertex] == other ||
            m_outgoing[destination_vertex] == destination_to_first_opposite)
            m_outgoing[destination_vertex] = first_opposite_to_origin;
        if (m_outgoing[first_opposite_vertex] == first_opposite_to_origin)
            m_outgoing[first_opposite_vertex] = origin_to_second_opposite;
        if (m_outgoing[second_opposite_vertex] == second_opposite_to_destination)
            m_outgoing[second_opposite_vertex] = destination_to_first_opposite;
        return true;
    }
}
