#include "cpgeo/cpgeo.h"
#include "surface_viewer.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace cpgeo
{
    CPGEO::CPGEO(const MeshView p_mesh, const SurfaceOptions &p_options)
        : CPGEO(TriangleMesh{{p_mesh.m_vertices.begin(), p_mesh.m_vertices.end()}, p_mesh.m_topology}, p_options)
    {
    }
    CPGEO::CPGEO(TriangleMesh p_mesh, const SurfaceOptions &p_options, SymmetryMap p_restored, std::vector<Point3> p_reference)
        : m_reconstructor(m_builder, m_mapper), m_state(m_builder.build(std::move(p_mesh), p_options, std::move(p_restored), std::move(p_reference)))
    {
        const auto &geometry = m_state.m_geometry;
        std::vector<bool> used(geometry.m_control_mesh.m_vertices.size());
        for (Index i : p_options.m_constraints.m_fixed_control_indices)
        {
            if (i < 0 || static_cast<std::size_t>(i) >= used.size() || used[i])
                throw std::invalid_argument("Invalid or duplicate fixed control");
            used[i] = true;
        }
        if (!geometry.m_symmetry.m_relations.empty() || !geometry.m_symmetry.m_transforms.empty())
            m_symmetry.validate_restored(geometry);
        else if (!p_options.m_constraints.m_generators.empty())
            symmetry_apply(p_options.m_constraints);
    }

    SurfaceSnapshot CPGEO::snapshot() const
    {
        const std::shared_lock lock(m_state_mutex);
        return m_state.m_geometry;
    }

    std::string CPGEO::export_html() const
    {
        const std::shared_lock lock(m_state_mutex);
        const auto &geometry = m_state.m_geometry;
        const auto mapped = m_mapper.evaluate_reference(m_state, geometry.m_reference_nodes, EvaluationOrder::position);
        std::ostringstream html;
        html.imbue(std::locale::classic());
        html << std::setprecision(std::numeric_limits<double>::max_digits10);
        const auto write_rows = [&](const auto &p_rows) {
            html << '[';
            for (std::size_t row = 0; row < p_rows.size(); ++row)
            {
                const auto &values = p_rows[row];
                if (row) html << ',';
                html << '[' << values[0] << ',' << values[1] << ',' << values[2] << ']';
            }
            html << ']';
        };
        constexpr std::string_view marker = "%GEOMETRY%";
        constexpr auto offset = detail::surface_viewer.find(marker);
        static_assert(offset != std::string_view::npos);
        html << detail::surface_viewer.substr(0, offset) << R"({"reference":)";
        write_rows(geometry.m_reference_nodes);
        html << R"(,"controls":)";
        write_rows(geometry.m_control_mesh.m_vertices);
        html << R"(,"mapped":)";
        write_rows(mapped.m_positions);
        html << R"(,"faces":)";
        write_rows(geometry.m_control_mesh.m_topology.triangles());
        html << '}' << detail::surface_viewer.substr(offset + marker.size());
        return std::move(html).str();
    }

    void CPGEO::set_control_points(const std::span<const Point3> p_controls, const bool p_force)
    {
        const std::unique_lock lock(m_state_mutex);
        auto &vertices = m_state.m_geometry.m_control_mesh.m_vertices;
        if (p_controls.size() != vertices.size())
            throw std::invalid_argument("Wrong number of control points");
        for (const auto &control_point : p_controls)
            for (const double coordinate : control_point)
                if (!std::isfinite(coordinate))
                    throw std::invalid_argument("Nonfinite control point");
        if (!p_force)
            for (Index i : m_state.m_geometry.m_options.m_constraints.m_fixed_control_indices)
                if (vertices[i] != p_controls[i])
                    throw std::invalid_argument("Fixed control moved");
        auto updated = std::vector<Point3>(p_controls.begin(), p_controls.end());
        m_state.m_geometry.m_symmetry.copy_images(updated);
        if (!p_force)
            for (Index i : m_state.m_geometry.m_options.m_constraints.m_fixed_control_indices)
                updated[i] = vertices[i];
        vertices.swap(updated);
    }

    std::vector<Index> CPGEO::fixed_control_indices() const
    {
        const std::shared_lock lock(m_state_mutex);
        return m_state.m_geometry.m_options.m_constraints.m_fixed_control_indices;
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
    void CPGEO::reconstruct(const ReconstructionOptions &p_options)
    {
        const std::unique_lock lock(m_state_mutex);
        m_state = m_reconstructor.reconstruct(m_state, p_options);
    }

    SymmetricMesh CPGEO::symmetry_preview(const SymmetryGroup &p_options) const
    {
        const std::shared_lock lock(m_state_mutex);
        auto group = p_options;
        if (group.m_fixed_control_indices.empty())
            group.m_fixed_control_indices = m_state.m_geometry.m_options.m_constraints.m_fixed_control_indices;
        return m_symmetry.build_group(m_state.m_geometry, group);
    }
    void CPGEO::symmetry_apply(const SymmetryGroup &p_options)
    {
        const std::unique_lock lock(m_state_mutex);
        if (!m_state.m_geometry.m_symmetry.m_relations.empty())
            throw std::invalid_argument("Construct a new surface to change its symmetry group");
        auto options = m_state.m_geometry.m_options;
        const auto &existing = options.m_constraints.m_fixed_control_indices;
        auto group = p_options;
        if (group.m_fixed_control_indices.empty())
            group.m_fixed_control_indices = existing;
        else if (!existing.empty() && existing != group.m_fixed_control_indices)
            throw std::invalid_argument("Construct a new surface to change fixed labels");
        auto candidate = m_symmetry.build_group(m_state.m_geometry, group);
        options.m_constraints = std::move(group);
        auto &fixed = options.m_constraints.m_fixed_control_indices;
        fixed.resize(candidate.m_correspondence.m_fixed_count);
        std::iota(fixed.begin(), fixed.end(), 0);
        m_state = m_builder.build(std::move(candidate.m_mesh), options,
                                        std::move(candidate.m_correspondence));
    }

    SplineFit CPGEO::fit_spline_patches(const FitOptions &p_options) const
    {
        const std::shared_lock lock(m_state_mutex);
        return m_reconstructor.fit_spline_patches(m_state, p_options);
    }
} // namespace cpgeo
