#include "cpgeo/cpgeo.h"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace cpgeo
{
    CPGEO::CPGEO(const MeshView p_mesh, const SurfaceOptions &p_options)
        : CPGEO(TriangleMesh{{p_mesh.m_vertices.begin(), p_mesh.m_vertices.end()}, p_mesh.m_topology}, p_options)
    {
    }
    CPGEO::CPGEO(TriangleMesh p_mesh, const SurfaceOptions &p_options)
        : m_reconstructor(m_builder, m_mapper), m_state(m_builder.build(std::move(p_mesh), p_options))
    {
    }

    SurfaceSnapshot CPGEO::snapshot() const
    {
        const std::shared_lock lock(m_state_mutex);
        return m_state.m_geometry;
    }

    void CPGEO::set_control_points(const std::span<const Point3> p_controls)
    {
        const std::unique_lock lock(m_state_mutex);
        auto &vertices = m_state.m_geometry.m_control_mesh.m_vertices;
        if (p_controls.size() != vertices.size())
            throw std::invalid_argument("Wrong number of control points");
        for (const auto &control_point : p_controls)
            for (const double coordinate : control_point)
                if (!std::isfinite(coordinate))
                    throw std::invalid_argument("Nonfinite control point");
        std::copy(p_controls.begin(), p_controls.end(), vertices.begin());
    }

    void CPGEO::replace_control_mesh(const MeshView p_mesh)
    {
        replace_control_mesh(TriangleMesh{{p_mesh.m_vertices.begin(), p_mesh.m_vertices.end()}, p_mesh.m_topology});
    }

    void CPGEO::replace_control_mesh(TriangleMesh p_mesh)
    {
        const std::unique_lock lock(m_state_mutex);
        m_state = m_builder.build(std::move(p_mesh), m_state.m_geometry.m_options);
    }

    EvaluationResult CPGEO::evaluate_reference(const std::span<const Point3> p_points,
                                                 const EvaluationOrder p_order) const
    {
        const std::shared_lock lock(m_state_mutex);
        return m_mapper.evaluate_reference(m_state, p_points, p_order);
    }

    EvaluationResult CPGEO::evaluate_uv(const std::span<const Point2> p_points, const EvaluationOrder p_order) const
    {
        const std::shared_lock lock(m_state_mutex);
        return m_mapper.evaluate_uv(m_state, p_points, p_order);
    }

    BasisValue CPGEO::basis_reference(const std::span<const Point3> p_points, const EvaluationOrder p_order) const
    {
        const std::shared_lock lock(m_state_mutex);
        return m_mapper.basis_reference(m_state, p_points, p_order);
    }

    BasisValue CPGEO::basis_uv(const std::span<const Point2> p_points, const EvaluationOrder p_order) const
    {
        const std::shared_lock lock(m_state_mutex);
        return m_mapper.basis_uv(m_state, p_points, p_order);
    }

    TriangleMesh CPGEO::sample_reference_mesh(const SamplingOptions &p_options,std::span<const Point3> p_seeds,std::size_t p_fixed) const
    {
        const std::shared_lock lock(m_state_mutex);
        return m_reconstructor.sample_reference_mesh(m_state, p_options, p_seeds, p_fixed);
    }
    TriangleMesh CPGEO::sample_mesh(const SamplingOptions &p_options, std::span<const Point3> p_seeds,
                                      std::size_t p_fixed) const
    {
        const std::shared_lock lock(m_state_mutex);
        return m_reconstructor.sample_mesh(m_state, p_options, p_seeds, p_fixed);
    }
    std::vector<Index> CPGEO::reconstruct(const ReconstructionOptions &p_options, std::span<const Index> p_fixed)
    {
        const std::unique_lock lock(m_state_mutex);
        auto result = m_reconstructor.reconstruct(m_state, p_options, p_fixed);
        m_state = std::move(result.m_candidate);
        return std::move(result.m_new_fixed_control_indices);
    }

    SymmetricMesh CPGEO::symmetry_preview(const SymmetryGroup &p_options) const
    {
        const std::shared_lock lock(m_state_mutex);
        return m_symmetry.build_group(m_state.m_geometry, p_options);
    }
    void CPGEO::symmetry_apply(const SymmetryGroup &p_options)
    {
        const std::unique_lock lock(m_state_mutex);
        auto candidate = m_symmetry.build_group(m_state.m_geometry, p_options);
        m_state = m_builder.build(std::move(candidate.m_mesh), m_state.m_geometry.m_options,
                                        std::move(candidate.m_correspondence));
    }

    SplineFit CPGEO::fit_spline_patches(const FitOptions &p_options) const
    {
        const std::shared_lock lock(m_state_mutex);
        return m_reconstructor.fit_spline_patches(m_state, p_options);
    }
} // namespace cpgeo
