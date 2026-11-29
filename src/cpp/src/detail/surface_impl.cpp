#include "detail/surface_impl.h"

namespace cpgeo
{
    Surface::Impl::Impl(const MeshView p_mesh, const SurfaceOptions &p_options)
        : m_builder{}, m_mapper{}, m_reconstructor(m_builder, m_mapper), m_symmetry{},
          m_state(m_builder.build(
              {{p_mesh.m_vertices.begin(), p_mesh.m_vertices.end()}, {p_mesh.m_triangles.begin(), p_mesh.m_triangles.end()}},
              p_options))
    {
    }
} // namespace cpgeo
