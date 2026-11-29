#pragma once

#include "../types/support_index_impl.h"
#include "../types/coordinates.h"

#include <memory>
#include <span>
#include <vector>

namespace cpgeo::detail
{
    // Built once per parameterization. Owns acceleration data derived from the
    // reference nodes and thresholds. Each query returns its own candidate list.
    class SupportIndex
    {
    public:
        /// Builds an owned index from unit-sphere nodes and their chord-distance thresholds.
        ///
        /// @param[in] p_reference_nodes Unit-sphere node coordinates in control-point order.
        /// @param[in] p_thresholds One support radius per node, measured as a chord distance.
        SupportIndex(std::span<const Point3> p_reference_nodes, std::span<const double> p_thresholds);

        /// Releases the acceleration data owned by this index.
        ~SupportIndex();

        /// Takes ownership of another support index.
        ///
        /// @param[in] p_other Source index whose acceleration data is transferred.
        SupportIndex(SupportIndex &&p_other) noexcept;

        /// Replaces the current index with the acceleration data of the source.
        ///
        /// @param[in] p_other Source index whose acceleration data is transferred.
        /// @return A reference to this index after ownership transfer.
        SupportIndex &operator=(SupportIndex &&p_other) noexcept;

        /// Queries the support index at a reference point.
        ///
        /// @param[in] p_reference_point One query direction on the unit reference sphere.
        /// @return An owned list of candidate control indices, independent of concurrent
        ///     queries.
        [[nodiscard]] std::vector<Index> candidates(const Point3 &p_reference_point) const;

    private:
        std::unique_ptr<SupportIndexImpl> m_impl;
    };
} // namespace cpgeo::detail
