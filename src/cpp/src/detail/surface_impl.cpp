#include "detail/surface_impl.h"

namespace cpgeo
{
    Surface::Impl::Impl(const MeshView mesh, const SurfaceOptions &options)
        : builder_{}, mapper_{}, reconstructor_(builder_, mapper_), symmetry_{},
          state_(builder_.build(
              {{mesh.vertices.begin(), mesh.vertices.end()}, {mesh.triangles.begin(), mesh.triangles.end()}},
              options))
    {
    }
} // namespace cpgeo
