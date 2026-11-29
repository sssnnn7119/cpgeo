#include "surface.h"
#include "detail/surface_impl.h"
#include <cmath>
#include <mutex>

namespace cpgeo
{
    Surface::Surface(const MeshView p_mesh, const SurfaceOptions &p_options)
        : m_impl(std::make_unique<Impl>(p_mesh, p_options))
    {
    }
    Surface::~Surface() = default;

    SurfaceSnapshot Surface::snapshot() const
    {
        const std::shared_lock lock(m_impl->m_state_mutex);
        return m_impl->m_state.m_geometry;
    }

    void Surface::set_control_points(const std::span<const Point3> p_controls)
    {
        const std::unique_lock lock(m_impl->m_state_mutex);
        auto &vertices = m_impl->m_state.m_geometry.m_control_mesh.m_vertices;
        if (p_controls.size() != vertices.size())
            throw std::invalid_argument("Wrong number of control points");
        for (const auto &control_point : p_controls)
            for (const double coordinate : control_point)
                if (!std::isfinite(coordinate))
                    throw std::invalid_argument("Nonfinite control point");
        std::copy(p_controls.begin(), p_controls.end(), vertices.begin());
    }

    void Surface::replace_control_mesh(const MeshView p_mesh)
    {
        const std::unique_lock lock(m_impl->m_state_mutex);
        m_impl->m_state = m_impl->m_builder.build(
            {{p_mesh.m_vertices.begin(), p_mesh.m_vertices.end()}, {p_mesh.m_triangles.begin(), p_mesh.m_triangles.end()}},
            m_impl->m_state.m_geometry.m_options);
    }

    EvaluationResult Surface::evaluate_reference(const std::span<const Point3> p_points,
                                                 const EvaluationOrder p_order) const
    {
        const std::shared_lock lock(m_impl->m_state_mutex);
        return m_impl->m_mapper.evaluate_reference(m_impl->m_state, p_points, p_order);
    }

    EvaluationResult Surface::evaluate_uv(const std::span<const Point2> p_points, const EvaluationOrder p_order) const
    {
        const std::shared_lock lock(m_impl->m_state_mutex);
        return m_impl->m_mapper.evaluate_uv(m_impl->m_state, p_points, p_order);
    }

    BasisValue Surface::basis_reference(const std::span<const Point3> p_points, const EvaluationOrder p_order) const
    {
        const std::shared_lock lock(m_impl->m_state_mutex);
        return m_impl->m_mapper.basis_reference(m_impl->m_state, p_points, p_order);
    }

    BasisValue Surface::basis_uv(const std::span<const Point2> p_points, const EvaluationOrder p_order) const
    {
        const std::shared_lock lock(m_impl->m_state_mutex);
        return m_impl->m_mapper.basis_uv(m_impl->m_state, p_points, p_order);
    }
} // namespace cpgeo

namespace cpgeo
{
    TriangleMesh Surface::sample_reference_mesh(const SamplingOptions &p_options,std::span<const Point3> p_seeds,std::size_t p_fixed) const
    {
        const std::shared_lock lock(m_impl->m_state_mutex);
        return m_impl->m_reconstructor.sample_reference_mesh(m_impl->m_state, p_options, p_seeds, p_fixed);
    }
    TriangleMesh Surface::sample_mesh(const SamplingOptions &p_options, std::span<const Point3> p_seeds,
                                      std::size_t p_fixed) const
    {
        const std::shared_lock lock(m_impl->m_state_mutex);
        return m_impl->m_reconstructor.sample_mesh(m_impl->m_state, p_options, p_seeds, p_fixed);
    }
    std::vector<Index> Surface::reconstruct(const ReconstructionOptions &p_options, std::span<const Index> p_fixed)
    {
        const std::unique_lock lock(m_impl->m_state_mutex);
        auto result = m_impl->m_reconstructor.reconstruct(m_impl->m_state, p_options, p_fixed);
        m_impl->m_state = std::move(result.m_candidate);
        return std::move(result.m_new_fixed_control_indices);
    }
} // namespace cpgeo

namespace cpgeo
{
    void Surface::Impl::apply_symmetry(SymmetricMesh p_candidate)
    {
        m_state = m_builder.build(std::move(p_candidate.m_mesh), m_state.m_geometry.m_options,
                                std::move(p_candidate.m_correspondence));
    }
    SymmetricMesh Surface::symmetry_mirror_preview(const SymmetryMirrorOptions &p_options) const
    {
        const std::shared_lock lock(m_impl->m_state_mutex);
        return m_impl->m_symmetry.mirror(m_impl->m_state.m_geometry, p_options);
    }
    void Surface::symmetry_mirror_apply(const SymmetryMirrorOptions &p_options)
    {
        const std::unique_lock lock(m_impl->m_state_mutex);
        m_impl->apply_symmetry(m_impl->m_symmetry.mirror(m_impl->m_state.m_geometry, p_options));
    }
    SymmetricMesh Surface::symmetry_rotational_preview(const SymmetryRotationalOptions &p_options) const
    {
        const std::shared_lock lock(m_impl->m_state_mutex);
        return m_impl->m_symmetry.rotational(m_impl->m_state.m_geometry, p_options);
    }
    void Surface::symmetry_rotational_apply(const SymmetryRotationalOptions &p_options)
    {
        const std::unique_lock lock(m_impl->m_state_mutex);
        m_impl->apply_symmetry(m_impl->m_symmetry.rotational(m_impl->m_state.m_geometry, p_options));
    }
} // namespace cpgeo

namespace cpgeo
{
    SplineFit Surface::fit_spline_patches(const FitOptions &p_options) const
    {
        const std::shared_lock lock(m_impl->m_state_mutex);
        return m_impl->m_reconstructor.fit_spline_patches(m_impl->m_state, p_options);
    }
} // namespace cpgeo
