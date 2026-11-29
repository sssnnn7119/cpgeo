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
        /// @param[in] point Query coordinate.
        /// @param[in] center Parent cell center.
        /// @return Child offset in [0,8).
        unsigned octant(const Point3 &point, const Point3 &center)
        {
            return unsigned(point[0] >= center[0]) | (unsigned(point[1] >= center[1]) << 1) |
                   (unsigned(point[2] >= center[2]) << 2);
        }

        /// Locates a child in the fixed reference cube.
        /// @param[in] center Parent center.
        /// @param[in] half Child half-width.
        /// @param[in] child Octant offset.
        /// @return Child center.
        Point3 child_center(const Point3 &center, const double half, const unsigned child)
        {
            return {center[0] + ((child & 1) ? half : -half), center[1] + ((child & 2) ? half : -half),
                    center[2] + ((child & 4) ? half : -half)};
        }
    } // namespace

    SupportIndex::SupportIndex(const std::span<const Point3> nodes, const std::span<const double> thresholds)
        : impl_(std::make_unique<SupportIndexImpl>())
    {
        if (nodes.size() != thresholds.size() || nodes.size() > std::size_t(std::numeric_limits<Index>::max()))
            throw std::invalid_argument("Invalid support index dimensions");
        auto &tree = *impl_;
        tree.nodes.assign(nodes.begin(), nodes.end());
        tree.radii.assign(thresholds.begin(), thresholds.end());
        tree.squared_radii.reserve(nodes.size());
        for (const double r : thresholds)
            tree.squared_radii.push_back(r * r);
        std::vector<Index> indices(nodes.size());
        std::iota(indices.begin(), indices.end(), 0);
        tree.cells.emplace_back();

        // Overlapping supports can occupy several leaves. Bound replication even for
        // meshes with nearly global support, and stop subdividing unselective cells.
        std::size_t extra_slots = std::min(nodes.size(), tree.leaf_indices.max_size() / 32) * 31;
        const auto build = [&](const auto &self, const std::size_t slot, const Point3 &center, const double half,
                               const std::span<const Index> members, const unsigned depth) -> void {
            if (members.size() > 48 && depth < 12) {
                std::array<std::vector<Index>, 8> buckets;
                std::size_t entries = 0;
                const double child_half = half / 2;
                for (unsigned child = 0; child < 8; ++child) {
                    const auto c = child_center(center, child_half, child);
                    const Point3 lower{c[0] - child_half, c[1] - child_half, c[2] - child_half};
                    const Point3 upper{c[0] + child_half, c[1] + child_half, c[2] + child_half};
                    auto &bucket = buckets[child];
                    for (const Index i : members) {
                        const auto &p = nodes[i];
                        double squared = 0;
                        for (int d = 0; d < 3; ++d) {
                            const double gap = std::max({0., lower[d] - p[d], p[d] - upper[d]});
                            squared += gap * gap;
                        }
                        if (squared <= tree.squared_radii[i] * (1 + rounding_margin) +
                                           4 * std::numeric_limits<double>::denorm_min())
                            bucket.push_back(i);
                    }
                    entries += bucket.size();
                }
                const auto extra = entries > members.size() ? entries - members.size() : 0;
                if (entries / 4 < members.size() && extra <= extra_slots) {
                    extra_slots -= extra;
                    const auto first = tree.cells.size();
                    tree.cells[slot].first_child = first;
                    tree.cells.resize(first + 8);
                    for (unsigned child = 0; child < 8; ++child)
                        self(self, first + child, child_center(center, child_half, child), child_half,
                             buckets[child], depth + 1);
                    return;
                }
            }
            tree.cells[slot].begin = tree.leaf_indices.size();
            tree.leaf_indices.insert(tree.leaf_indices.end(), members.begin(), members.end());
            tree.cells[slot].end = tree.leaf_indices.size();
        };
        build(build, 0, {}, root_half_width, indices, 0);
    }

    SupportIndex::~SupportIndex() = default;
    SupportIndex::SupportIndex(SupportIndex &&) noexcept = default;
    SupportIndex &SupportIndex::operator=(SupportIndex &&) noexcept = default;

    std::vector<Index> SupportIndex::candidates(const Point3 &point) const
    {
        const auto &tree = *impl_;
        Point3 center{};
        double half = root_half_width;
        std::size_t slot = 0;
        while (tree.cells[slot].first_child) {
            const auto child = octant(point, center);
            slot = tree.cells[slot].first_child + child;
            half /= 2;
            center = child_center(center, half, child);
        }
        const auto &cell = tree.cells[slot];
        std::vector<Index> result(cell.end - cell.begin);
        std::size_t count = 0;
        for (auto j = cell.begin; j < cell.end; ++j) {
            const Index i = tree.leaf_indices[j];
            const auto &p = tree.nodes[i];
            const double x = point[0] - p[0], y = point[1] - p[1], z = point[2] - p[2];
            const double squared = x * x + y * y + z * z, r2 = tree.squared_radii[i];
            // The thin boundary band retains the original strict hypot < radius predicate.
            bool active = squared < r2;
            if (std::abs(squared - r2) <=
                std::max(r2 * rounding_margin, 4 * std::numeric_limits<double>::denorm_min()))
                active = std::hypot(x, y, z) < tree.radii[i];
            result[count] = i;
            count += active;
        }
        result.resize(count);
        return result;
    }
} // namespace cpgeo::detail
