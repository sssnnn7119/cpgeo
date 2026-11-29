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
        /// Retains complete source faces beyond the mirror clearance, reducing it to obtain one boundary.
        ///
        /// @param[in] mesh Triangle mesh in physical space.
        /// @param[in] options Mirror plane, offset in physical coordinates, and side to retain.
        /// @return The retained half and its boundary loop in local vertex indices.
        [[nodiscard]] static MirrorHalf extract_mirror_half(MeshView mesh, const SymmetryMirrorOptions &options);

        /// Bridges the retained boundary and its reflected copy with an oriented strip of triangles.
        ///
        /// @param[in] half Retained physical half-mesh and its ordered boundary loop.
        /// @param[in] options Mirror plane, offset in physical coordinates, and side to retain.
        /// @return The closed mesh and mirror correspondence.
        [[nodiscard]] static SymmetricMesh reflect_and_stitch(const MirrorHalf &half,
                                                              const SymmetryMirrorOptions &options);

        /// Selects a connected sector of complete source faces and locates both seam chains.
        ///
        /// @param[in] mesh Triangle mesh in physical space.
        /// @param[in] options Number of periods about the physical Z axis.
        /// @return The sector mesh and its ordered left and right seam indices.
        [[nodiscard]] static RotationSector extract_rotation_sector(MeshView mesh,
                                                                    const SymmetryRotationalOptions &options);

        /// Copies the sector in period order, zipper-stitches the seams, and closes the polar loops.
        ///
        /// @param[in] sector Fundamental sector with ordered vertices on its two seams.
        /// @param[in] options Number of periods about the physical Z axis.
        /// @return A closed physical mesh and its periodic control-point correspondence.
        [[nodiscard]] static SymmetricMesh rotate_and_stitch(const RotationSector &sector,
                                                             const SymmetryRotationalOptions &options);
    };
} // namespace cpgeo::detail
