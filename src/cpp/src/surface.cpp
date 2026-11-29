#include "surface.h"
#include "detail/surface_impl.h"
#include <cmath>
#include <mutex>

namespace cpgeo
{
    Surface::Surface(const MeshView mesh, const SurfaceOptions &options)
        : impl_(std::make_unique<Impl>(mesh, options))
    {
    }
    Surface::~Surface() = default;

    SurfaceSnapshot Surface::snapshot() const
    {
        const std::shared_lock lock(impl_->state_mutex_);
        return impl_->state_.geometry;
    }

    void Surface::set_control_points(const std::span<const Point3> controls)
    {
        const std::unique_lock lock(impl_->state_mutex_);
        auto &vertices = impl_->state_.geometry.control_mesh.vertices;
        if (controls.size() != vertices.size())
            throw std::invalid_argument("Wrong number of control points");
        for (const auto &p : controls)
            for (const double x : p)
                if (!std::isfinite(x))
                    throw std::invalid_argument("Nonfinite control point");
        std::copy(controls.begin(), controls.end(), vertices.begin());
    }

    void Surface::replace_control_mesh(const MeshView mesh)
    {
        const std::unique_lock lock(impl_->state_mutex_);
        impl_->state_ = impl_->builder_.build(
            {{mesh.vertices.begin(), mesh.vertices.end()}, {mesh.triangles.begin(), mesh.triangles.end()}},
            impl_->state_.geometry.options);
    }

    EvaluationResult Surface::evaluate_reference(const std::span<const Point3> points,
                                                 const EvaluationOrder order) const
    {
        const std::shared_lock lock(impl_->state_mutex_);
        return impl_->mapper_.evaluate_reference(impl_->state_, points, order);
    }

    EvaluationResult Surface::evaluate_uv(const std::span<const Point2> points, const EvaluationOrder order) const
    {
        const std::shared_lock lock(impl_->state_mutex_);
        return impl_->mapper_.evaluate_uv(impl_->state_, points, order);
    }

    BasisValue Surface::basis_reference(const std::span<const Point3> points, const EvaluationOrder order) const
    {
        const std::shared_lock lock(impl_->state_mutex_);
        return impl_->mapper_.basis_reference(impl_->state_, points, order);
    }

    BasisValue Surface::basis_uv(const std::span<const Point2> points, const EvaluationOrder order) const
    {
        const std::shared_lock lock(impl_->state_mutex_);
        return impl_->mapper_.basis_uv(impl_->state_, points, order);
    }
} // namespace cpgeo

namespace cpgeo
{
    TriangleMesh Surface::sample_reference_mesh(const SamplingOptions &options,std::span<const Point3> seeds,std::size_t fixed) const
    {
        const std::shared_lock lock(impl_->state_mutex_);
        return impl_->reconstructor_.sample_reference_mesh(impl_->state_, options, seeds, fixed);
    }
    TriangleMesh Surface::sample_mesh(const SamplingOptions &options, std::span<const Point3> seeds,
                                      std::size_t fixed) const
    {
        const std::shared_lock lock(impl_->state_mutex_);
        return impl_->reconstructor_.sample_mesh(impl_->state_, options, seeds, fixed);
    }
    std::vector<Index> Surface::reconstruct(const ReconstructionOptions &options, std::span<const Index> fixed)
    {
        const std::unique_lock lock(impl_->state_mutex_);
        auto result = impl_->reconstructor_.reconstruct(impl_->state_, options, fixed);
        impl_->state_ = std::move(result.candidate);
        return std::move(result.new_fixed_control_indices);
    }
} // namespace cpgeo

namespace cpgeo
{
    void Surface::Impl::apply_symmetry(SymmetricMesh candidate)
    {
        state_ = builder_.build(std::move(candidate.mesh), state_.geometry.options,
                                std::move(candidate.correspondence));
    }
    SymmetricMesh Surface::symmetry_mirror_preview(const SymmetryMirrorOptions &options) const
    {
        const std::shared_lock lock(impl_->state_mutex_);
        return impl_->symmetry_.mirror(impl_->state_.geometry, options);
    }
    void Surface::symmetry_mirror_apply(const SymmetryMirrorOptions &options)
    {
        const std::unique_lock lock(impl_->state_mutex_);
        impl_->apply_symmetry(impl_->symmetry_.mirror(impl_->state_.geometry, options));
    }
    SymmetricMesh Surface::symmetry_rotational_preview(const SymmetryRotationalOptions &options) const
    {
        const std::shared_lock lock(impl_->state_mutex_);
        return impl_->symmetry_.rotational(impl_->state_.geometry, options);
    }
    void Surface::symmetry_rotational_apply(const SymmetryRotationalOptions &options)
    {
        const std::unique_lock lock(impl_->state_mutex_);
        impl_->apply_symmetry(impl_->symmetry_.rotational(impl_->state_.geometry, options));
    }
} // namespace cpgeo

namespace cpgeo
{
    SplineFit Surface::fit_spline_patches(const FitOptions &options) const
    {
        const std::shared_lock lock(impl_->state_mutex_);
        return impl_->reconstructor_.fit_spline_patches(impl_->state_, options);
    }
} // namespace cpgeo
