#pragma once

#include <span>
#include <vector>

#include "../types/surface_snapshot.h"
#include "../types/stitching_limits.h"
#include "../types/symmetric_mesh.h"
#include "../types/symmetry_group.h"
#include "../types/symmetry_patch.h"

namespace cpgeo::detail
{
    /// Cuts complete source faces, copies the primary patch and stitches its open boundaries.
    class SurfaceSymmetry
    {
      public:
        /// Builds a symmetric control mesh with a fixed prefix and copy-time correspondence.
        /// @param[in] p_source Original physical control mesh.
        /// @param[in] p_options Finite generators, primary direction, spacing and fixed controls.
        /// @return Closed mesh and indexed homogeneous transformations.
        [[nodiscard]] SymmetricMesh build_group(const SurfaceSnapshot &p_source,
                                                const SymmetryGroup &p_options) const;

      private:
        /// Plane data used exclusively to delimit the primary symmetry region.
        struct CuttingPlane
        {
            Point3 m_normal{1., 0., 0.};
            double m_offset = 0.;

            /// Measures a point's signed physical distance from the plane.
            /// @param[in] p_point Physical control position.
            /// @return Positive distance on the retained side.
            [[nodiscard]] double signed_distance(const Point3 &p_point) const noexcept;
        };

        /// Lists inward bisectors indexed by the neighboring group element.
        /// @param[in] p_group Finite group with identity first.
        /// @param[in] p_center Common fixed point.
        /// @param[in] p_direction Interior primary direction.
        /// @return One plane for every nonidentity element, in group order.
        [[nodiscard]] static std::vector<CuttingPlane> cutting_planes(std::span<const AffineTransform> p_group,
                                                                      const Point3 &p_center,
                                                                      const Point3 &p_direction);

        /// Identifies the bisectors with a two-dimensional boundary inside the primary cone.
        /// @param[in] p_planes All inward group bisectors.
        /// @param[in] p_direction Interior primary direction.
        /// @return A flag for each actual neighboring chamber.
        [[nodiscard]] static std::vector<char> active_boundaries(std::span<const CuttingPlane> p_planes,
                                                                 const Point3 &p_direction);

        /// Selects source vertices and complete faces strictly inside the primary chamber.
        /// @param[in] p_source Source control mesh.
        /// @param[in] p_group Finite symmetry group, identity first.
        /// @param[in] p_center Common fixed point.
        /// @param[in] p_direction Interior primary direction.
        /// @param[in] p_spacing Physical control spacing near the cut.
        /// @param[in] p_margin Distance of the retained rim from the cutting boundary.
        /// @param[in] p_fixed_indices Input prescribed vertices retained inside the cut.
        /// @return Primary mesh, original vertex indices and directed boundary edges.
        [[nodiscard]] SymmetryPatch extract_patch(const SurfaceSnapshot &p_source,
                                                  std::span<const AffineTransform> p_group, const Point3 &p_center,
                                                  const Point3 &p_direction, double p_spacing, double p_margin,
                                                  std::span<const Index> p_fixed_indices) const;

        /// Copies source faces and records each primary/image relation during vertex creation.
        /// @param[in] p_patch Retained source topology and boundary edges.
        /// @param[in] p_group Group transformations for all copies.
        /// @param[in] p_limits Angle bounds and source-feature search preference.
        /// @return Stitched mesh and correspondence in copy order.
        [[nodiscard]] SymmetricMesh copy_and_stitch(const SymmetryPatch &p_patch,
                                                    std::span<const AffineTransform> p_group,
                                                    const StitchingLimits &p_limits) const;
    };
} // namespace cpgeo::detail
