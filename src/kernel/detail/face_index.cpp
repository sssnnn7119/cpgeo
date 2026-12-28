#include "detail/face_index.h"
#include "utils/mesh_quality.h"

#include <algorithm>
#include <cmath>

namespace cpgeo::detail
{
    FaceIndex::FaceIndex(const std::span<const Point3> p_points, const HalfEdgeMesh &p_topology)
        : m_topology(p_topology), m_bounds(p_topology.triangles().size()),
          m_slabs(1 + static_cast<std::size_t>(std::sqrt(m_bounds.size())))
    {
        if (p_points.empty())
            return;
        auto low = p_points.front(), high = low;
        for (const auto &point : p_points)
            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                low[axis] = std::min(low[axis], point[axis]);
                high[axis] = std::max(high[axis], point[axis]);
            }
        for (std::size_t axis = 1; axis < 3; ++axis)
            if (high[axis] - low[axis] > high[m_axis] - low[m_axis])
                m_axis = axis;
        m_origin = low[m_axis];
        m_width = (high[m_axis] - m_origin) / m_slabs.size();
        if (!(m_width > 0.) || !std::isfinite(m_width))
            m_width = 1.;
        for (std::size_t slot = 0; slot < m_bounds.size(); ++slot)
            insert(p_points, static_cast<Index>(slot));
    }

    std::size_t FaceIndex::slab(const double p_coordinate) const
    {
        return static_cast<std::size_t>(std::clamp((p_coordinate - m_origin) / m_width, 0.,
                                                  static_cast<double>(m_slabs.size() - 1)));
    }

    const Triangle &FaceIndex::face(const Index p_slot) const
    {
        const auto originals = m_topology.triangles();
        const auto index = static_cast<std::size_t>(p_slot);
        return index < originals.size() ? originals[index] : m_pending[index - originals.size()];
    }

    void FaceIndex::insert(const std::span<const Point3> p_points, const Index p_slot)
    {
        auto &bounds = m_bounds[p_slot];
        bounds = utils::triangle_bounds(p_points, face(p_slot));
        const auto last = slab(bounds[m_axis + 3]);
        for (auto index = slab(bounds[m_axis]); index <= last; ++index)
            m_slabs[index].push_back(p_slot);
    }

    void FaceIndex::erase(const Index p_slot)
    {
        const auto &bounds = m_bounds[p_slot];
        const auto last = slab(bounds[m_axis + 3]);
        for (auto index = slab(bounds[m_axis]); index <= last; ++index)
            std::erase(m_slabs[index], p_slot);
    }

    bool FaceIndex::intersects(const std::span<const Point3> p_points, const std::span<const Index> p_removed,
                               const std::span<const Triangle> p_added) const
    {
        for (std::size_t index = 0; index < p_added.size(); ++index)
        {
            const auto &candidate = p_added[index];
            for (const auto &prior : p_added.first(index))
                if (utils::intersecting_interiors(p_points, candidate, prior))
                    return true;
            const auto bounds = utils::triangle_bounds(p_points, candidate);
            const auto first = slab(bounds[m_axis]), last = slab(bounds[m_axis + 3]);
            for (auto bucket = first; bucket <= last; ++bucket)
                for (const Index slot : m_slabs[bucket])
                    if (!utils::separated_bounds(bounds, m_bounds[slot]) &&
                        (bucket == first || bucket == slab(m_bounds[slot][m_axis])) &&
                        std::ranges::find(p_removed, slot) == p_removed.end() &&
                        utils::intersecting_interiors(p_points, candidate, face(slot)))
                        return true;
        }
        return false;
    }

    void FaceIndex::refresh(const std::span<const Point3> p_points, const EdgeFlipCandidate &p_flip)
    {
        for (const Index slot : {p_flip.m_half_edge / 3, p_flip.m_twin / 3})
        {
            erase(slot);
            insert(p_points, slot);
        }
    }

    void FaceIndex::replace(const std::span<const Point3> p_points, const std::span<const Index> p_removed,
                            const std::span<const Triangle> p_added)
    {
        for (const Index slot : p_removed)
            erase(slot);
        for (const auto &triangle : p_added)
        {
            const auto slot = static_cast<Index>(m_bounds.size());
            m_bounds.emplace_back();
            m_pending.push_back(triangle);
            insert(p_points, slot);
        }
    }
}
