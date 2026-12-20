#include "detail/support_index.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace cpgeo::detail
{
    namespace
    {
        // Dyadic bounds keep child faces identical on both sides of a split.
        constexpr double root_half_width = 1.0 + 0x1p-24;
        constexpr double rounding_margin = 8 * std::numeric_limits<double>::epsilon();

        /// Returns the octant on the high side of each coordinate tie.
        /// @param[in] p_point Query coordinate.
        /// @param[in] p_center Parent cell center.
        /// @return Child offset in [0,8).
        unsigned octant(const Point3 &p_point, const Point3 &p_center)
        {
            return unsigned(p_point[0] >= p_center[0]) | (unsigned(p_point[1] >= p_center[1]) << 1) |
                   (unsigned(p_point[2] >= p_center[2]) << 2);
        }

        /// Locates a child in the fixed reference cube.
        /// @param[in] p_center Parent center.
        /// @param[in] p_half Child half-width.
        /// @param[in] p_child Octant offset.
        /// @return Child center.
        Point3 child_center(const Point3 &p_center, const double p_half, const unsigned p_child)
        {
            return {p_center[0] + ((p_child & 1) ? p_half : -p_half), p_center[1] + ((p_child & 2) ? p_half : -p_half),
                    p_center[2] + ((p_child & 4) ? p_half : -p_half)};
        }
    } // namespace

    SupportIndex::SupportIndex(const std::span<const Point3> p_nodes, const std::span<const double> p_thresholds)
        : m_impl(std::make_unique<SupportIndexImpl>())
    {
        if (p_nodes.size() != p_thresholds.size() || p_nodes.size() > std::size_t(std::numeric_limits<Index>::max()))
            throw std::invalid_argument("Invalid support index dimensions");
        auto &tree = *m_impl;
        tree.m_nodes.assign(p_nodes.begin(), p_nodes.end());
        tree.m_radii.assign(p_thresholds.begin(), p_thresholds.end());
        tree.m_squared_radii.reserve(p_nodes.size());
        for (const double support_radius : p_thresholds)
            tree.m_squared_radii.push_back(support_radius * support_radius);
        std::vector<Index> indices(p_nodes.size());
        std::iota(indices.begin(), indices.end(), 0);
        tree.m_cells.emplace_back();

        // Overlapping supports can occupy several leaves. Bound replication even for
        // meshes with nearly global support, and stop subdividing unselective cells.
        std::size_t extra_slots = std::min(p_nodes.size(), tree.m_leaf_indices.max_size() / 32) * 31;
        const auto build = [&](const auto &p_self, const std::size_t p_slot, const Point3 &p_center, const double p_half,
                               const std::span<const Index> p_members, const unsigned p_depth) -> void {
            if (p_members.size() > 48 && p_depth < 12) {
                std::array<std::vector<Index>, 8> buckets;
                std::size_t entries = 0;
                const double child_half = p_half / 2;
                for (unsigned child = 0; child < 8; ++child) {
                    const auto octant_center = child_center(p_center, child_half, child);
                    const Point3 lower{octant_center[0] - child_half, octant_center[1] - child_half,
                                       octant_center[2] - child_half};
                    const Point3 upper{octant_center[0] + child_half, octant_center[1] + child_half,
                                       octant_center[2] + child_half};
                    auto &bucket = buckets[child];
                    for (const Index control_index : p_members) {
                        const auto &reference_node = p_nodes[control_index];
                        double squared = 0;
                        for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis) {
                            const double gap =
                                std::max({0., lower[coordinate_axis] - reference_node[coordinate_axis],
                                          reference_node[coordinate_axis] - upper[coordinate_axis]});
                            squared += gap * gap;
                        }
                        if (squared <= tree.m_squared_radii[control_index] * (1 + rounding_margin) +
                                           4 * std::numeric_limits<double>::denorm_min())
                            bucket.push_back(control_index);
                    }
                    entries += bucket.size();
                }
                const auto extra = entries > p_members.size() ? entries - p_members.size() : 0;
                if (entries / 4 < p_members.size() && extra <= extra_slots) {
                    extra_slots -= extra;
                    const auto first = tree.m_cells.size();
                    tree.m_cells[p_slot].m_first_child = first;
                    tree.m_cells.resize(first + 8);
                    for (unsigned child = 0; child < 8; ++child)
                        p_self(p_self, first + child, child_center(p_center, child_half, child), child_half,
                             buckets[child], p_depth + 1);
                    return;
                }
            }
            tree.m_cells[p_slot].m_begin = tree.m_leaf_indices.size();
            tree.m_leaf_indices.insert(tree.m_leaf_indices.end(), p_members.begin(), p_members.end());
            tree.m_cells[p_slot].m_end = tree.m_leaf_indices.size();
        };
        build(build, 0, {}, root_half_width, indices, 0);
    }

    SupportIndex::~SupportIndex() = default;
    SupportIndex::SupportIndex(SupportIndex &&) noexcept = default;
    SupportIndex &SupportIndex::operator=(SupportIndex &&) noexcept = default;

    std::vector<Index> SupportIndex::candidates(const Point3 &p_point) const
    {
        std::vector<Index> result;
        candidates(p_point, result);
        return result;
    }

    void SupportIndex::candidates(const Point3 &p_point, std::vector<Index> &p_result) const
    {
        const auto &tree = *m_impl;
        Point3 center{};
        double half = root_half_width;
        std::size_t slot = 0;
        while (tree.m_cells[slot].m_first_child) {
            const auto child = octant(p_point, center);
            slot = tree.m_cells[slot].m_first_child + child;
            half /= 2;
            center = child_center(center, half, child);
        }
        const auto &cell = tree.m_cells[slot];
        p_result.resize(cell.m_end - cell.m_begin);
        std::size_t count = 0;
        for (auto leaf_entry = cell.m_begin; leaf_entry < cell.m_end; ++leaf_entry) {
            const Index control_index = tree.m_leaf_indices[leaf_entry];
            const auto &reference_node = tree.m_nodes[control_index];
            const double x_distance = p_point[0] - reference_node[0], y_distance = p_point[1] - reference_node[1],
                         z_distance = p_point[2] - reference_node[2];
            const double squared = x_distance * x_distance + y_distance * y_distance + z_distance * z_distance,
                         squared_radius = tree.m_squared_radii[control_index];
            // The thin boundary band retains the original strict hypot < radius predicate.
            bool active = squared < squared_radius;
            if (std::abs(squared - squared_radius) <=
                std::max(squared_radius * rounding_margin, 4 * std::numeric_limits<double>::denorm_min()))
                active = std::hypot(x_distance, y_distance, z_distance) < tree.m_radii[control_index];
            p_result[count] = control_index;
            count += active;
        }
        p_result.resize(count);
    }
} // namespace cpgeo::detail
