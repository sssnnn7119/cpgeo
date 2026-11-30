#include "half_edge_mesh.h"

#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace cpgeo
{
    HalfEdgeMesh::HalfEdgeMesh(const std::size_t p_vertex_count, std::vector<Triangle> p_triangles)
        : m_triangles(std::move(p_triangles))
    {
        constexpr auto limit = static_cast<std::size_t>(std::numeric_limits<Index>::max());
        if (p_vertex_count > limit || m_triangles.size() > limit / 3)
            throw std::length_error("Half-edge mesh exceeds the index range");
        m_outgoing.assign(p_vertex_count, m_invalid);
        m_twins.assign(m_triangles.size() * 3, m_invalid);
        std::vector<std::size_t> face_counts(p_vertex_count);
        std::unordered_map<std::uint64_t, Index> first_edge;

        for (Index edge = 0; static_cast<std::size_t>(edge) < m_twins.size(); ++edge)
        {
            // start point
            const Index origin_vertex = origin(edge);
            // end point
            const Index destination_vertex = origin(next(edge));

            if (origin_vertex < 0 || destination_vertex < 0 ||
                static_cast<std::size_t>(origin_vertex) >= p_vertex_count ||
                static_cast<std::size_t>(destination_vertex) >= p_vertex_count ||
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
                if (m_twins[other] != m_invalid || origin(other) == origin_vertex)
                    throw std::invalid_argument("Nonmanifold edge or inconsistent winding");
                if (origin(next(next(other))) == origin(next(next(edge))))
                    throw std::invalid_argument("Duplicate triangle");
                m_twins[other] = edge;
                m_twins[edge] = other;
            }
            m_outgoing[origin_vertex] = edge;
            ++face_counts[origin_vertex];
        }

        // ensure that each vertex fan is connected, starting from the outgoing boundary edge if present
        for (Index edge = 0; static_cast<std::size_t>(edge) < m_twins.size(); ++edge)
            if (m_twins[edge] == m_invalid)
                m_outgoing[origin(edge)] = edge;

        // Starting on the outgoing boundary visits the complete open fan in face order.
        for (std::size_t vertex = 0; vertex < p_vertex_count; ++vertex)
        {
            const Index start = m_outgoing[vertex];
            Index edge = start;
            std::size_t visited = 0;
            while (edge != m_invalid)
            {
                ++visited;
                edge = m_twins[next(next(edge))];
                if (edge == start)
                    break;
            }
            if (visited != face_counts[vertex])
                throw std::invalid_argument("Disconnected triangle fan at vertex");
        }
    }

    std::span<const Triangle> HalfEdgeMesh::triangles() const noexcept { return m_triangles; }
    std::size_t HalfEdgeMesh::vertex_count() const noexcept { return m_outgoing.size(); }
    Index HalfEdgeMesh::outgoing(const Index p_vertex) const { return m_outgoing.at(p_vertex); }
    Index HalfEdgeMesh::origin(const Index p_edge) const { return m_triangles.at(p_edge / 3).at(p_edge % 3); }
    Index HalfEdgeMesh::next(const Index p_edge) noexcept { return p_edge % 3 == 2 ? p_edge - 2 : p_edge + 1; }
    Index HalfEdgeMesh::twin(const Index p_edge) const { return m_twins.at(p_edge); }

    std::vector<std::vector<Index>> HalfEdgeMesh::boundary_loops() const
    {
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

    bool HalfEdgeMesh::flip_edge(const Index p_edge)
    {
        const Index other = twin(p_edge);
        if (other == m_invalid)
            return false;
        // Replace the shared diagonal with the edge between the two opposite vertices.
        const Index destination_to_first_opposite = next(p_edge),
                    first_opposite_to_origin = next(destination_to_first_opposite);
        const Index origin_to_second_opposite = next(other),
                    second_opposite_to_destination = next(origin_to_second_opposite);
        const Index origin_vertex = origin(p_edge), destination_vertex = origin(other),
                    first_opposite_vertex = origin(first_opposite_to_origin),
                    second_opposite_vertex = origin(second_opposite_to_destination);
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
        m_triangles[p_edge / 3][p_edge % 3] = first_opposite_vertex;
        m_triangles[destination_to_first_opposite / 3][destination_to_first_opposite % 3] =
            second_opposite_vertex;
        m_triangles[first_opposite_to_origin / 3][first_opposite_to_origin % 3] = destination_vertex;
        m_triangles[other / 3][other % 3] = second_opposite_vertex;
        m_triangles[origin_to_second_opposite / 3][origin_to_second_opposite % 3] = first_opposite_vertex;
        m_triangles[second_opposite_to_destination / 3][second_opposite_to_destination % 3] = origin_vertex;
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
        if (m_outgoing[origin_vertex] == p_edge || m_outgoing[origin_vertex] == origin_to_second_opposite)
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
