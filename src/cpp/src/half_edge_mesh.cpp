#include "half_edge_mesh.h"

#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace cpgeo
{
    HalfEdgeMesh::HalfEdgeMesh(const std::size_t vertex_count, std::vector<Triangle> triangles)
        : triangles_(std::move(triangles))
    {
        constexpr auto limit = static_cast<std::size_t>(std::numeric_limits<Index>::max());
        if (vertex_count > limit || triangles_.size() > limit / 3)
            throw std::length_error("Half-edge mesh exceeds the index range");
        outgoing_.assign(vertex_count, invalid);
        twins_.assign(triangles_.size() * 3, invalid);
        std::vector<std::size_t> face_counts(vertex_count);
        std::unordered_map<std::uint64_t, Index> first_edge;

        for (Index edge = 0; static_cast<std::size_t>(edge) < twins_.size(); ++edge) {
            const Index a = origin(edge);
            const Index b = origin(next(edge));
            if (a < 0 || b < 0 || static_cast<std::size_t>(a) >= vertex_count ||
                static_cast<std::size_t>(b) >= vertex_count || a == b)
                throw std::invalid_argument("Invalid triangle vertex indices");
            const auto lo = static_cast<std::uint64_t>(a < b ? a : b);
            const auto hi = static_cast<std::uint64_t>(a < b ? b : a);
            const auto [entry, inserted] = first_edge.emplace((lo << 32) | hi, edge);
            if (!inserted) {
                const Index other = entry->second;
                if (twins_[other] != invalid || origin(other) == a)
                    throw std::invalid_argument("Nonmanifold edge or inconsistent winding");
                if (origin(next(next(other))) == origin(next(next(edge))))
                    throw std::invalid_argument("Duplicate triangle");
                twins_[other] = edge;
                twins_[edge] = other;
            }
            outgoing_[a] = edge;
            ++face_counts[a];
        }

        for (Index edge = 0; static_cast<std::size_t>(edge) < twins_.size(); ++edge)
            if (twins_[edge] == invalid)
                outgoing_[origin(edge)] = edge;

        // Starting on the outgoing boundary visits the complete open fan in face order.
        for (std::size_t vertex = 0; vertex < vertex_count; ++vertex) {
            const Index start = outgoing_[vertex];
            Index edge = start;
            std::size_t visited = 0;
            while (edge != invalid) {
                ++visited;
                edge = twins_[next(next(edge))];
                if (edge == start)
                    break;
            }
            if (visited != face_counts[vertex])
                throw std::invalid_argument("Disconnected triangle fan at vertex");
        }
    }

    std::span<const Triangle> HalfEdgeMesh::triangles() const noexcept { return triangles_; }
    std::size_t HalfEdgeMesh::vertex_count() const noexcept { return outgoing_.size(); }
    Index HalfEdgeMesh::outgoing(const Index vertex) const { return outgoing_.at(vertex); }
    Index HalfEdgeMesh::origin(const Index edge) const { return triangles_.at(edge / 3).at(edge % 3); }
    Index HalfEdgeMesh::next(const Index edge) noexcept { return edge % 3 == 2 ? edge - 2 : edge + 1; }
    Index HalfEdgeMesh::twin(const Index edge) const { return twins_.at(edge); }

    std::vector<std::vector<Index>> HalfEdgeMesh::boundary_loops() const
    {
        std::vector<std::vector<Index>> loops;
        std::vector<bool> visited(vertex_count());
        for (std::size_t vertex = 0; vertex < vertex_count(); ++vertex) {
            const Index start = outgoing_[vertex];
            if (visited[vertex] || start == invalid || twin(start) != invalid)
                continue;
            auto &loop = loops.emplace_back();
            Index edge = start;
            do {
                const Index a = origin(edge);
                loop.push_back(a);
                visited[a] = true;
                edge = outgoing_[origin(next(edge))];
            } while (edge != start);
        }
        return loops;
    }

    bool HalfEdgeMesh::flip_edge(const Index edge)
    {
        const Index other = twin(edge);
        if (other == invalid)
            return false;
        // (a,b,c), (b,a,d) become (c,d,b), (d,c,a) at the same face slots.
        const Index bc = next(edge), ca = next(bc);
        const Index ad = next(other), db = next(ad);
        const Index a = origin(edge), b = origin(other), c = origin(ca), d = origin(db);
        const Index start = outgoing_[c];
        Index cursor = start;
        do {
            if (origin(next(cursor)) == d || origin(next(next(cursor))) == d)
                return false;
            cursor = twin(next(next(cursor)));
        } while (cursor != invalid && cursor != start);

        const Index bc_twin = twin(bc), db_twin = twin(db);
        triangles_[edge / 3][edge % 3] = c;
        triangles_[bc / 3][bc % 3] = d;
        triangles_[ca / 3][ca % 3] = b;
        triangles_[other / 3][other % 3] = d;
        triangles_[ad / 3][ad % 3] = c;
        triangles_[db / 3][db % 3] = a;
        const Index ca_twin = twin(ca), ad_twin = twin(ad);
        // Old perimeter slots bc, ca, ad, db move to ca, ad, db, bc respectively.
        const std::array<std::pair<Index, Index>, 4> perimeter{{
            {ca, bc_twin}, {ad, ca_twin}, {db, ad_twin}, {bc, db_twin}}};
        for (const auto &[slot, opposite] : perimeter) {
            twins_[slot] = opposite;
            if (opposite != invalid)
                twins_[opposite] = slot;
        }
        if (outgoing_[a] == edge || outgoing_[a] == ad) outgoing_[a] = db;
        if (outgoing_[b] == other || outgoing_[b] == bc) outgoing_[b] = ca;
        if (outgoing_[c] == ca) outgoing_[c] = ad;
        if (outgoing_[d] == db) outgoing_[d] = bc;
        return true;
    }
}
