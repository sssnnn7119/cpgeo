#pragma once

#include "surface_builder.h"
#include "surface_mapper.h"
#include "surface_reconstructor.h"
#include "../types/surface_state.h"
#include "surface_symmetry.h"
#include "../surface.h"
#include "../types/mesh_view.h"
#include "../types/surface_options.h"
#include "../types/symmetric_mesh.h"

#include <shared_mutex>

namespace cpgeo
{
    // Construct dependencies in declaration order. Only the facade acquires this
    // lock; its components and their workers operate within that call's lifetime.
    class Surface::Impl
    {
    public:
        /// Builds the initial state and binds the reconstruction components to this instance.
        ///
        /// @param[in] control_mesh Closed genus-zero control mesh in physical space, with faces
        ///     indexing its vertices.
        /// @param[in] options Control influence count.
        Impl(MeshView control_mesh, const SurfaceOptions &options);

        /// Publishes the rebuilt candidate and its correspondence together. The caller must
        /// hold the writer lock.
        ///
        /// @param[in] candidate Owned physical mesh and its control-point correspondence to
        ///     publish.
        void apply_symmetry(SymmetricMesh candidate);

    private:
        friend class Surface;

        mutable std::shared_mutex state_mutex_;
        const detail::SurfaceBuilder builder_;
        const detail::SurfaceMapper mapper_;
        const detail::SurfaceReconstructor reconstructor_;
        const detail::SurfaceSymmetry symmetry_;
        detail::SurfaceState state_;
    };
} // namespace cpgeo
