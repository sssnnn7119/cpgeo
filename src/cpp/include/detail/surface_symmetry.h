#pragma once

#include "../types/mirror_half.h"
#include "../types/rotation_sector.h"
#include "../types/mesh_view.h"
#include "../types/surface_snapshot.h"
#include "../types/symmetric_mesh.h"
#include "../types/symmetry_mirror_options.h"
#include "../types/symmetry_rotational_options.h"

namespace cpgeo::detail
{
    // Operates on the physical control mesh. Both preview and apply use these
    // operations; the returned indices refer to vertices of the returned mesh.
    class SurfaceSymmetry
    {
    public:
        /// Reflects the retained physical half-mesh across the selected plane.
        ///
        /// @param[in] source Physical control geometry from the source snapshot.
        /// @param[in] options Mirror plane, offset in physical coordinates, and side to retain.
        /// @return A symmetric mesh and its corresponding control-point pairs.
        [[nodiscard]] SymmetricMesh mirror(const SurfaceSnapshot &source,
                                           const SymmetryMirrorOptions &options) const;

        /// Repeats a physical sector about the Z axis.
        ///
        /// @param[in] source Physical control geometry from the source snapshot.
        /// @param[in] options Number of periods about the physical Z axis.
        /// @return A periodic mesh and control indices grouped by period.
        [[nodiscard]] SymmetricMesh rotational(const SurfaceSnapshot &source,
                                               const SymmetryRotationalOptions &options) const;

    private:

        /// Cuts the physical mesh at the selected mirror plane.
        ///
        /// @param[in] mesh Triangle mesh in physical space.
        /// @param[in] options Mirror plane, offset in physical coordinates, and side to retain.
        /// @return The retained half and its boundary loop in local vertex indices.
        [[nodiscard]] static MirrorHalf extract_mirror_half(MeshView mesh, const SymmetryMirrorOptions &options);

        /// Joins a half-mesh to its reflection with consistent winding.
        ///
        /// @param[in] half Retained physical half-mesh and its ordered boundary loop.
        /// @param[in] options Mirror plane, offset in physical coordinates, and side to retain.
        /// @return The closed mesh and mirror correspondence.
        [[nodiscard]] static SymmetricMesh reflect_and_stitch(const MirrorHalf &half,
                                                              const SymmetryMirrorOptions &options);

        /// Cuts out one fundamental rotation sector.
        ///
        /// @param[in] mesh Triangle mesh in physical space.
        /// @param[in] options Number of periods about the physical Z axis.
        /// @return The sector mesh and its ordered left and right seam indices.
        [[nodiscard]] static RotationSector extract_rotation_sector(MeshView mesh,
                                                                    const SymmetryRotationalOptions &options);

        /// Joins periodic copies of a sector, including the last-to-first seam.
        ///
        /// @param[in] sector Fundamental sector with ordered vertices on its two seams.
        /// @param[in] options Number of periods about the physical Z axis.
        /// @return A closed physical mesh and its periodic control-point correspondence.
        [[nodiscard]] static SymmetricMesh rotate_and_stitch(const RotationSector &sector,
                                                             const SymmetryRotationalOptions &options);
    };
} // namespace cpgeo::detail
