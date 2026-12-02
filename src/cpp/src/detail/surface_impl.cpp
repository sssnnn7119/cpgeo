#include "detail/surface_impl.h"

namespace cpgeo
{
    Surface::Impl::Impl(TriangleMesh p_mesh, const SurfaceOptions &p_options)
        : m_builder{}, m_mapper{}, m_reconstructor(m_builder, m_mapper), m_symmetry{},
          m_state(m_builder.build(
              std::move(p_mesh), p_options))
    {
    }
} // namespace cpgeo
