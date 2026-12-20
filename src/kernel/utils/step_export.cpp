#include "utils/step_export.h"

#ifdef CPGEO_WITH_GMSH
extern "C"
{
#include <gmshc.h>
}

#include <algorithm>
#include <cmath>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <system_error>
#include <type_traits>
#include <vector>
#endif

namespace cpgeo::utils
{
    namespace fs = std::filesystem;

#ifdef CPGEO_WITH_GMSH
    namespace
    {
        // All callers share Gmsh's current model and OpenCASCADE's STEP unit settings.
        std::mutex writer_mutex;

        /// Check the C API status before consuming any geometric result.
        template <class Function, class... Args>
        auto call(Function p_function, Args... p_args)
        {
            int error = 0;
            if constexpr (std::is_void_v<std::invoke_result_t<Function, Args..., int *>>)
            {
                p_function(p_args..., &error);
                if (error)
                    throw std::invalid_argument("Gmsh STEP operation failed");
            }
            else
            {
                const auto tag = p_function(p_args..., &error);
                if (error)
                    throw std::invalid_argument("Gmsh STEP construction failed");
                return tag;
            }
        }

        /// Keep the caller's model and options intact while constructing a private solid.
        class StepSession
        {
        public:
            StepSession() = default;
            StepSession(const StepSession &) = delete;
            StepSession &operator=(const StepSession &) = delete;

            /// Enter a new model after capturing any existing session's current settings.
            void start(const std::string &p_name)
            {
                if (!call(gmshIsInitialized))
                {
                    call(gmshInitialize, 0, nullptr, 0, 0);
                    m_owned = true;
                }
                else
                {
                    char *name = nullptr;
                    call(gmshModelGetCurrent, &name);
                    m_previous.reset(name);
                    char *unit = nullptr;
                    call(gmshOptionGetString, "Geometry.OCCTargetUnit", &unit);
                    m_unit.reset(unit);
                    call(gmshOptionGetNumber, "General.Terminal", &m_terminal);
                    call(gmshOptionGetNumber, "Geometry.Tolerance", &m_tolerance);
                    m_restore = true;
                }
                call(gmshOptionSetNumber, "General.Terminal", 0.);
                call(gmshOptionSetNumber, "Geometry.Tolerance", 1.e-7);
                call(gmshOptionSetString, "Geometry.OCCTargetUnit", "MM");
                call(gmshModelAdd, p_name.c_str());
                m_added = true;
            }

            ~StepSession()
            {
                int ignored = 0;
                if (m_owned)
                    gmshFinalize(&ignored);
                else if (m_restore)
                {
                    if (m_added)
                    {
                        gmshModelRemove(&ignored);
                        gmshModelSetCurrent(m_previous.get(), &ignored);
                    }
                    gmshOptionSetString("Geometry.OCCTargetUnit", m_unit.get(), &ignored);
                    gmshOptionSetNumber("Geometry.Tolerance", m_tolerance, &ignored);
                    gmshOptionSetNumber("General.Terminal", m_terminal, &ignored);
                }
            }

        private:
            bool m_owned = false;
            bool m_added = false;
            bool m_restore = false;
            std::unique_ptr<char, decltype(&gmshFree)> m_previous{nullptr, gmshFree};
            std::unique_ptr<char, decltype(&gmshFree)> m_unit{nullptr, gmshFree};
            double m_terminal = 0.;
            double m_tolerance = 0.;
        };

        /// Clamped bicubic axes have four copies of each endpoint and simple interior knots.
        std::vector<int> multiplicities(const std::vector<double> &p_breaks)
        {
            if (p_breaks.size() < 2 || p_breaks.size() > 129 || p_breaks.front() != 0. || p_breaks.back() != 1.)
                throw std::invalid_argument("Invalid cubic knot partition");
            for (std::size_t index = 1; index < p_breaks.size(); ++index)
                if (!(p_breaks[index] > p_breaks[index - 1]))
                    throw std::invalid_argument("Expected increasing distinct knots");
            std::vector<int> result(p_breaks.size(), 1);
            result.front() = result.back() = 4;
            return result;
        }

        /// Convert one v-fast CPGEO control net to Gmsh's u-fast point ordering.
        int add_patch(const SplinePatch &p_patch)
        {
            const auto &u = p_patch.m_u_breaks;
            const auto &v = p_patch.m_v_breaks;
            const auto u_counts = multiplicities(u);
            const auto v_counts = multiplicities(v);
            const auto rows = u.size() + 2;
            const auto columns = v.size() + 2;
            if (p_patch.m_poles.size() != rows * columns)
                throw std::invalid_argument("Inconsistent bicubic control net");

            std::vector<int> points, construction;
            points.reserve(rows * columns);
            construction.reserve(2 * rows * columns);
            for (std::size_t column = 0; column < columns; ++column)
                for (std::size_t row = 0; row < rows; ++row)
                {
                    const auto &point = p_patch.m_poles[row * columns + column];
                    if (!std::ranges::all_of(point, [](double p_value) { return std::isfinite(p_value); }))
                        throw std::invalid_argument("Invalid spline pole");
                    const auto tag = call(gmshModelOccAddPoint, point[0], point[1], point[2], 0., -1);
                    points.push_back(tag);
                    construction.insert(construction.end(), {0, tag});
                }
            const int face = call(gmshModelOccAddBSplineSurface, points.data(), points.size(),
                                  static_cast<int>(rows), -1, 3, 3, nullptr, 0, u.data(), u.size(), v.data(), v.size(),
                                  u_counts.data(), u_counts.size(), v_counts.data(), v_counts.size(), nullptr, 0, 0);
            call(gmshModelOccRemove, construction.data(), construction.size(), 0);
            return face;
        }

        /// Return the combined topological boundary as dimension-tag pairs.
        std::vector<int> boundary(std::span<const int> p_entities)
        {
            int *data = nullptr;
            std::size_t count = 0;
            call(gmshModelGetBoundary, p_entities.data(), p_entities.size(), &data, &count, 1, 0, 0);
            const std::unique_ptr<int, decltype(&gmshFree)> owner(data, gmshFree);
            if (!count)
                return {};
            return {data, data + count};
        }

        /// Sew all input patches and keep only the faces belonging to the closed solid.
        void build_solid(const std::span<const SplinePatch> p_patches)
        {
            std::vector<int> faces, originals;
            for (const auto &patch : p_patches)
            {
                const int face = add_patch(patch);
                faces.push_back(face);
                originals.insert(originals.end(), {2, face});
            }
            const int shell = call(gmshModelOccAddSurfaceLoop, faces.data(), faces.size(), -1, 1);
            const int volume = call(gmshModelOccAddVolume, &shell, 1, -1);
            call(gmshModelOccRemove, originals.data(), originals.size(), 1);
            call(gmshModelOccSynchronize);

            const int entity[] = {3, volume};
            const auto sewn = boundary(entity);
            if (sewn.size() != faces.size() * 2 || !boundary(sewn).empty())
                throw std::invalid_argument("Expected a single closed shell covering the fitted faces");
            double mass = 0.;
            call(gmshModelOccGetMass, 3, volume, &mass);
            if (!std::isfinite(mass) || mass <= 0.)
                throw std::invalid_argument("Expected a positive solid volume");
        }
    } // namespace

    void write_step(const std::span<const SplinePatch> p_patches, const fs::path &p_path)
    {
        if (p_patches.empty() || p_path.filename().empty() ||
            p_path.native().find(fs::path::value_type{}) != fs::path::string_type::npos)
            throw std::invalid_argument("Expected spline patches and a STEP file path");

        const std::lock_guard lock(writer_mutex);
        const auto name = "cpgeo-step-" + std::to_string(std::random_device{}());
        StepSession session;
        session.start(name);
        build_solid(p_patches);

        // A fixed suffix selects the STEP writer, including for a destination named *.stp.
        const auto directory = p_path.parent_path() / ("." + name);
        const auto temporary = directory / "solid.step";
        if (!fs::create_directory(directory))
            throw fs::filesystem_error("Create STEP directory", directory, std::make_error_code(std::errc::file_exists));
        try
        {
            const auto path = temporary.u8string();
            int error = 0;
            gmshWrite(std::string(path.begin(), path.end()).c_str(), &error);
            if (error || !fs::is_regular_file(temporary) || !fs::file_size(temporary))
                throw fs::filesystem_error("Write STEP", temporary, std::make_error_code(std::errc::io_error));
            fs::rename(temporary, p_path);
        }
        catch (...)
        {
            std::error_code ignored;
            fs::remove(temporary, ignored);
            fs::remove(directory, ignored);
            throw;
        }
        std::error_code ignored;
        fs::remove(directory, ignored);
    }
#else
    void write_step(std::span<const SplinePatch>, const fs::path &)
    {
        throw GmshUnavailable("STEP export requires a build with the Gmsh SDK");
    }
#endif
} // namespace cpgeo::utils
