#include "cpgeo/cpgeo.h"
#include "surface_viewer.h"
#include "detail/spline_exporter.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace cpgeo
{
    namespace
    {
        namespace fs = std::filesystem;

        // Fixed-width little-endian arrays. Only the coordinate and index rows cross the file boundary.
        constexpr std::array<std::uint8_t, 8> signature{'C', 'P', 'G', 'E', 'O', 1, '\r', '\n'};
        static_assert(std::endian::native == std::endian::little);
        static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);
        static_assert(sizeof(Point3) == 24 && sizeof(Triangle) == 12 && sizeof(AffineTransform) == 96);

        /// Normalizes the model suffix while preserving the directory and dotted names.
        /// @param[in] p_path Requested file path in the native filesystem encoding.
        /// @return Destination of a newly saved model.
        fs::path model_path(fs::path p_path)
        {
            const auto name = p_path.filename();
            if (name.empty() || name == "." || name == ".." ||
                p_path.native().find(fs::path::value_type{}) != fs::path::string_type::npos)
                throw std::invalid_argument("Expected a model file name");
            if (p_path.extension() == ".npz")
                p_path.replace_extension(".cpgeo");
            else if (p_path.extension() != ".cpgeo" && name != ".cpgeo")
                p_path += ".cpgeo";
            return p_path;
        }
    } // namespace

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

    void CPGEO::save(const fs::path &p_path) const
    {
        const auto destination = model_path(p_path);
        const auto data = save();

        // Exclusive creation keeps concurrent writers on distinct files, even across processes.
        auto sequence = std::chrono::steady_clock::now().time_since_epoch().count();
        fs::path temporary;
        std::FILE *output = nullptr;
        do
        {
            temporary = destination.parent_path() / (".cpgeo-" + std::to_string(sequence++) + ".tmp");
#ifdef _WIN32
            const auto error = ::_wfopen_s(&output, temporary.c_str(), L"wbx");
#else
            output = std::fopen(temporary.c_str(), "wbx");
            const int error = output ? 0 : errno;
#endif
            if (error && error != EEXIST)
                throw fs::filesystem_error("Create model file", temporary, {error, std::generic_category()});
        } while (!output);

        // Closing flushes the archive before the directory entry changes.
        const auto written = std::fwrite(data.data(), 1, data.size(), output);
        const auto failed = std::ferror(output);
        const auto closed = std::fclose(output);
        try
        {
            if (written != data.size() || failed || closed)
                throw fs::filesystem_error("Write model file", temporary, std::make_error_code(std::errc::io_error));
            fs::rename(temporary, destination);
        }
        catch (...)
        {
            std::error_code ignored;
            fs::remove(temporary, ignored);
            throw;
        }
    }

    CPGEO CPGEO::load(const fs::path &p_path)
    {
        const auto source = model_path(p_path);
        if (fs::is_directory(source))
            throw fs::filesystem_error("Read model file", source, std::make_error_code(std::errc::is_a_directory));

        std::ifstream input;
        input.exceptions(std::ios::badbit | std::ios::failbit);
        input.open(source, std::ios::binary | std::ios::ate);
        const auto length = static_cast<std::streamoff>(input.tellg());
        std::vector<std::uint8_t> data;
        if (!std::in_range<std::streamsize>(length) || !std::in_range<std::size_t>(length) ||
            static_cast<std::size_t>(length) > data.max_size())
            throw std::length_error("Model file exceeds the addressable size");
        data.resize(static_cast<std::size_t>(length));
        input.seekg(0);
        if (!data.empty())
            input.read(reinterpret_cast<char *>(data.data()), static_cast<std::streamsize>(length));
        return load(data);
    }

    std::vector<std::uint8_t> CPGEO::save() const
    {
        std::vector<std::uint8_t> data(signature.begin(), signature.end());
        const auto append = [&](const auto &p_values) {
            const auto bytes = std::as_bytes(std::span(p_values));
            if (bytes.size() > data.max_size() - data.size())
                throw std::length_error("Model exceeds addressable size");
            if (!bytes.empty())
            {
                const auto offset = data.size();
                data.resize(offset + bytes.size());
                std::memcpy(data.data() + offset, bytes.data(), bytes.size());
            }
        };
        const auto rows = [&](const auto &p_values) {
            append(std::array<std::uint64_t, 1>{p_values.size()});
            append(p_values);
        };

        // Copy all arrays from the same locked surface state.
        const std::shared_lock lock(m_state_mutex);
        const auto &geometry = m_state.m_geometry;
        const auto &mesh = geometry.m_control_mesh;
        const auto &group = geometry.m_options.m_constraints;
        const auto &map = geometry.m_symmetry;
        append(std::array<std::uint64_t, 2>{geometry.m_options.m_influence_count, map.m_fixed_count});
        append(std::array{group.m_spacing, group.m_min_triangle_angle_degrees, group.m_max_normal_angle_degrees});
        append(group.m_primary_direction);
        rows(mesh.m_vertices);
        rows(mesh.m_topology.triangles());
        rows(geometry.m_reference_nodes);
        rows(group.m_fixed_control_indices);
        rows(group.m_generators);
        rows(map.m_relations);
        rows(map.m_transforms);
        return data;
    }

    CPGEO CPGEO::load(std::span<const std::uint8_t> p_data)
    {
        if (p_data.size() < signature.size() || !std::ranges::equal(signature, p_data.first(signature.size())))
            throw std::invalid_argument("Invalid CPGEO model signature");
        p_data = p_data.subspan(signature.size());
        const auto read = [&](auto &p_values) {
            auto bytes = std::as_writable_bytes(std::span(p_values));
            if (bytes.size() > p_data.size())
                throw std::invalid_argument("Truncated model");
            if (!bytes.empty())
                std::memcpy(bytes.data(), p_data.data(), bytes.size());
            p_data = p_data.subspan(bytes.size());
        };
        const auto rows = [&]<class Row>(std::vector<Row> &p_values) {
            std::array<std::uint64_t, 1> count;
            read(count);
            if (count[0] > p_data.size() / sizeof(Row) || count[0] > p_values.max_size())
                throw std::invalid_argument("Invalid model array length");
            p_values.resize(static_cast<std::size_t>(count[0]));
            read(p_values);
        };

        // Restore the construction parameters before importing the mesh.
        SurfaceOptions options;
        auto &group = options.m_constraints;
        SymmetryMap map;
        std::array<std::uint64_t, 2> counts;
        std::array<double, 3> settings;
        read(counts);
        read(settings);
        if (!std::in_range<std::size_t>(counts[0]) || !std::in_range<std::size_t>(counts[1]))
            throw std::invalid_argument("Invalid model counts");
        options.m_influence_count = static_cast<std::size_t>(counts[0]);
        map.m_fixed_count = static_cast<std::size_t>(counts[1]);
        group.m_spacing = settings[0];
        group.m_min_triangle_angle_degrees = settings[1];
        group.m_max_normal_angle_degrees = settings[2];
        read(group.m_primary_direction);

        std::vector<Point3> vertices, reference;
        std::vector<Triangle> faces;
        rows(vertices);
        rows(faces);
        rows(reference);
        rows(group.m_fixed_control_indices);
        rows(group.m_generators);
        rows(map.m_relations);
        rows(map.m_transforms);
        if (!p_data.empty() || reference.size() != vertices.size() || map.m_fixed_count > vertices.size())
            throw std::invalid_argument("Inconsistent CPGEO model dimensions");

        // Rebuild half-edge connectivity, support thresholds and the spatial index.
        return CPGEO(TriangleMesh(std::move(vertices), std::move(faces)), options, std::move(map), std::move(reference));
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
        return detail::SplineExporter::fit(m_state, p_options);
    }

    void CPGEO::export_step(const std::filesystem::path &p_path, const FitOptions &p_options) const
    {
#ifdef CPGEO_WITH_GMSH
        // Release the surface read lock before entering the shared Gmsh session.
        const auto fit = fit_spline_patches(p_options);
        detail::SplineExporter::write_step(fit.m_patches, p_path);
#else
        throw detail::GmshUnavailable("STEP export requires a build with the Gmsh SDK");
#endif
    }
} // namespace cpgeo
