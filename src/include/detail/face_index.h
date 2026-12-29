#pragma once

#include "../half_edge_mesh.h"

#include <array>
#include <span>
#include <vector>

namespace cpgeo::detail
{
    /// Dynamic physical intersection queries for edits to a borrowed half-edge mesh.
    class FaceIndex
    {
    public:
        /// Indexes original faces in slabs along the longest physical axis.
        /// @param[in] p_points Physical vertex coordinates.
        /// @param[in] p_topology Mesh whose face slots remain stable during this pass.
        FaceIndex(std::span<const Point3> p_points, const HalfEdgeMesh &p_topology);

        /// Checks candidate faces against each other and against the retained mesh.
        /// @param[in] p_points Physical positions including trial points.
        /// @param[in] p_removed Slots replaced by this edit.
        /// @param[in] p_added Proposed triangles in physical vertex numbering.
        /// @return True for any overlap beyond a shared vertex or edge.
        [[nodiscard]] bool intersects(std::span<const Point3> p_points, std::span<const Index> p_removed,
                                      std::span<const Triangle> p_added) const;

        /// Updates both affected slots after a committed flip.
        /// @param[in] p_points Physical vertex coordinates.
        /// @param[in] p_flip Committed edge flip.
        void refresh(std::span<const Point3> p_points, const EdgeFlipCandidate &p_flip);

        /// Indexes a pending split or collapse before the batch is compacted.
        /// @param[in] p_points Physical coordinates including pending vertices.
        /// @param[in] p_removed Original face slots removed from the index.
        /// @param[in] p_added Faces to include in subsequent collision queries.
        void replace(std::span<const Point3> p_points, std::span<const Index> p_removed,
                     std::span<const Triangle> p_added);

    private:
        /// @param[in] p_coordinate Physical position on the indexing axis.
        /// @return Slab index clamped to the original mesh extent.
        [[nodiscard]] std::size_t slab(double p_coordinate) const;
        /// @param[in] p_slot Original or pending face slot.
        /// @return Borrowed face in the current index.
        [[nodiscard]] const Triangle &face(Index p_slot) const;
        /// @param[in] p_points Physical vertex coordinates.
        /// @param[in] p_slot Slot to add to all overlapping slabs.
        void insert(std::span<const Point3> p_points, Index p_slot);
        /// @param[in] p_slot Slot to remove from all overlapping slabs.
        void erase(Index p_slot);

        const HalfEdgeMesh &m_topology;
        std::vector<Triangle> m_pending;
        std::vector<std::array<double, 6>> m_bounds;
        std::vector<std::vector<Index>> m_slabs;
        std::size_t m_axis = 0;
        double m_origin = 0.;
        double m_width = 1.;
    };
}
