#include "utils/surface_functions.h"
#include "utils/sphere_frame.h"
#include "utils/chart_derivatives.h"
#include "utils/parallel_rows.h"
#include <stdexcept>

namespace cpgeo
{
    std::vector<Point2> reference_to_uv(const std::span<const Point3> points)
    {
        return utils::map_rows(points.size(), [&](const auto i) { return utils::project_to_chart(points[i], {}); });
    }

    EvaluationResult uv_to_reference(const std::span<const Point2> uv, const EvaluationOrder order)
    {
        if (order < EvaluationOrder::position || order > EvaluationOrder::second)
            throw std::invalid_argument("Invalid derivative order");
        EvaluationResult result;
        if (order >= EvaluationOrder::first)
            result.first.resize(uv.size());
        if (order == EvaluationOrder::second)
            result.second.resize(uv.size());
        result.positions = utils::map_rows(uv.size(), [&](const auto i) {
            const auto point = utils::lift_from_chart(uv[i], {});
            if (order >= EvaluationOrder::first)
                result.first[i] = utils::chart_first(point, {});
            if (order == EvaluationOrder::second)
                result.second[i] = utils::chart_second(point, {}, result.first[i]);
            return point;
        });
        return result;
    }
} // namespace cpgeo

#include "types/backend_unavailable_error.h"
#include "types/numerical_error.h"
#include <chrono>
#include <cmath>
#include <mutex>
#ifdef CPGEO_WITH_OCCT
#include <BRepBuilderAPI_MakeFace.hxx>
#include <BRepBuilderAPI_MakeSolid.hxx>
#include <BRepBuilderAPI_Sewing.hxx>
#include <BRepCheck_Analyzer.hxx>
#include <BRepLib.hxx>
#include <BOPAlgo_ArgumentAnalyzer.hxx>
#include <BRep_Tool.hxx>
#include <Geom_BSplineSurface.hxx>
#include <STEPControl_Writer.hxx>
#include <STEPControl_Reader.hxx>
#include <TopExp_Explorer.hxx>
#include <TopoDS.hxx>
#include <TopoDS_Solid.hxx>
#include <Interface_Static.hxx>
#endif

namespace cpgeo
{
    void write_step(const SplineFit &fit, const std::filesystem::path &path)
    {
        if (path.empty() || fit.patches.empty())
            throw std::invalid_argument("Expected STEP path and fitted patches");
#ifdef CPGEO_WITH_OCCT
        static std::mutex writer_mutex;
        const std::lock_guard lock(writer_mutex);
        BRepBuilderAPI_Sewing sewing(1e-7);
        try
        {
            for (const auto &patch : fit.patches)
            {
                const int nu = static_cast<int>(patch.u_breaks.size()),
                          nv = static_cast<int>(patch.v_breaks.size());
                if (nu < 2 || nv < 2 || patch.poles.size() != std::size_t(nu + 2) * (nv + 2))
                    throw std::invalid_argument("Invalid patch layout");
                TColgp_Array2OfPnt poles(1, nu + 2, 1, nv + 2);
                for (int i = 0; i < nu + 2; ++i)
                    for (int j = 0; j < nv + 2; ++j)
                    {
                        const auto &p = patch.poles[i * (nv + 2) + j];
                        poles.SetValue(i + 1, j + 1, gp_Pnt(p[0], p[1], p[2]));
                    }
                const auto knots = [](const std::vector<double> &values) {
                    TColStd_Array1OfReal result(1, static_cast<int>(values.size()));
                    for (int i = 1; i <= result.Upper(); ++i)
                        result.SetValue(i, values[i - 1]);
                    return result;
                };
                const auto multiplicities = [](const int count) {
                    TColStd_Array1OfInteger result(1, count);
                    result.Init(1);
                    result.SetValue(1, 4);
                    result.SetValue(count, 4);
                    return result;
                };
                Handle(Geom_BSplineSurface) s =
                    new Geom_BSplineSurface(poles, knots(patch.u_breaks), knots(patch.v_breaks),
                                            multiplicities(nu), multiplicities(nv), 3, 3);
                const BRepBuilderAPI_MakeFace face(s, 1e-7);
                if (!face.IsDone())
                    throw NumericalError("Cannot form a trimmed patch face");
                sewing.Add(face.Face());
            }
            sewing.Perform();
            const auto shell = sewing.SewedShape();
            if (shell.IsNull() || shell.ShapeType() != TopAbs_SHELL || !BRep_Tool::IsClosed(shell))
                throw NumericalError("Fitted patches do not sew into a single closed shell");
            auto solid = BRepBuilderAPI_MakeSolid(TopoDS::Shell(shell)).Solid();
            if (!BRepLib::OrientClosedSolid(solid) || !BRepCheck_Analyzer(solid).IsValid())
                throw NumericalError("Invalid fitted STEP solid");
            const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
            auto temp = path.parent_path() / (".cpgeo-step-" + std::to_string(stamp));
            while (!std::filesystem::create_directory(temp))
                temp += "x";
            const auto file = temp / "solid.stp";
            try
            {
                {
                    STEPControl_Writer writer;
                    Interface_Static::SetCVal("write.step.unit", "MM");
                    if (writer.Transfer(solid, STEPControl_ManifoldSolidBrep) != IFSelect_RetDone)
                        throw NumericalError("STEP transfer failed");
                    if (writer.Write(file.string().c_str()) != IFSelect_RetDone)
                        throw std::ios_base::failure("STEP write failed");
                }
                STEPControl_Reader reader;
                if (reader.ReadFile(file.string().c_str()) != IFSelect_RetDone || reader.TransferRoots() != 1)
                    throw NumericalError("STEP round trip failed");
                const auto shape = reader.OneShape();
                TopExp_Explorer solids(shape, TopAbs_SOLID);
                if (!solids.More() || !BRepCheck_Analyzer(solids.Current()).IsValid())
                    throw NumericalError("Invalid imported STEP solid");
                const auto imported = solids.Current();
                BOPAlgo_ArgumentAnalyzer check;
                check.SetShape1(imported);
                check.SelfInterMode() = true;
                check.Perform();
                if (check.HasErrors() || check.HasFaulty())
                    throw NumericalError("Imported STEP solid self-intersects");
                std::size_t face_count = 0;
                for (TopExp_Explorer faces(imported, TopAbs_FACE); faces.More(); faces.Next())
                    ++face_count;
                if (face_count != fit.patches.size())
                    throw NumericalError("STEP round trip changed the fitted face count");
                solids.Next();
                if (solids.More())
                    throw NumericalError("STEP file contains multiple solids");
                std::filesystem::rename(file, path);
            }
            catch (...)
            {
                std::error_code ignored;
                std::filesystem::remove_all(temp, ignored);
                throw;
            }
            std::error_code ignored;
            std::filesystem::remove(temp, ignored);
        }
        catch (const Standard_Failure &error)
        {
            throw NumericalError(error.GetMessageString());
        }
#else
        throw BackendUnavailableError("Open CASCADE STEP backend is unavailable");
#endif
    }
} // namespace cpgeo
