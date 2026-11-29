"""Export fitted bicubic patches as one validated millimetre STEP solid."""

from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import OCP
from OCP.BRep import BRep_Tool
from OCP.BRepAlgoAPI import BRepAlgoAPI_Check
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepLib import BRepLib
from OCP.Geom import Geom_BSplineSurface
from OCP.IFSelect import IFSelect_RetDone
from OCP.Interface import Interface_Static
from OCP.STEPControl import STEPControl_ManifoldSolidBrep, STEPControl_Reader, STEPControl_Writer
from OCP.TopAbs import TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS
from OCP.gp import gp_Pnt

# OCP 8 exposes the array templates and shell cast under their new names.
if OCP.__version__.startswith("7."):
    from OCP.TColgp import TColgp_Array2OfPnt as PointGrid
    from OCP.TColStd import TColStd_Array1OfInteger as IntArray, TColStd_Array1OfReal as RealArray
    _as_shell = TopoDS.Shell_s
else:
    from OCP.collections import Array1_double as RealArray, Array1_int as IntArray, Array2_gp_Pnt as PointGrid
    _as_shell = TopoDS.Shell

_tolerance = 1e-7
_writer_lock = Lock()


def _clamped_knots(p_breaks):
    """Return distinct knots and multiplicities for a clamped cubic axis."""
    knots = RealArray(1, len(p_breaks))
    multiplicities = IntArray(1, len(p_breaks))
    multiplicities.Init(1)
    multiplicities.SetValue(1, 4)
    multiplicities.SetValue(len(p_breaks), 4)
    for index, value in enumerate(p_breaks, 1):
        knots.SetValue(index, value)
    return knots, multiplicities


def _make_solid(p_poles, p_breaks):
    """Sew the bicubic faces into one closed, oriented solid."""
    sewing = BRepBuilderAPI_Sewing(_tolerance)
    for grid, (u_breaks, v_breaks) in zip(p_poles, p_breaks, strict=True):
        points = PointGrid(1, grid.shape[0], 1, grid.shape[1])
        for u_pole_index, row in enumerate(grid, 1):
            for v_pole_index, point in enumerate(row, 1):
                points.SetValue(u_pole_index, v_pole_index, gp_Pnt(*point))
        u_knots, u_multiplicities = _clamped_knots(u_breaks)
        v_knots, v_multiplicities = _clamped_knots(v_breaks)
        surface = Geom_BSplineSurface(points, u_knots, v_knots, u_multiplicities, v_multiplicities, 3, 3)
        face = BRepBuilderAPI_MakeFace(surface, _tolerance)
        if not face.IsDone():
            raise ValueError("Cannot form a fitted patch face")
        sewing.Add(face.Face())
    sewing.Perform()
    shell = sewing.SewedShape()
    if shell.IsNull() or shell.ShapeType() != TopAbs_SHELL or not BRep_Tool.IsClosed_s(shell):
        raise ValueError("Fitted patches do not sew into a single closed shell")
    solid = BRepBuilderAPI_MakeSolid(_as_shell(shell)).Solid()
    if not BRepLib.OrientClosedSolid_s(solid) or not BRepCheck_Analyzer(solid).IsValid():
        raise ValueError("Invalid fitted STEP solid")
    return solid


def _validate_step(p_file, p_face_count):
    """Read the file back and check the solid, self-intersections and face count."""
    reader = STEPControl_Reader()
    if reader.ReadFile(str(p_file)) != IFSelect_RetDone:
        raise ValueError("STEP round trip failed to read the file")
    reader.SetSystemLengthUnit(1.0)
    if reader.TransferRoots() != 1:
        raise ValueError("STEP round trip failed")
    solids = TopExp_Explorer(reader.OneShape(), TopAbs_SOLID)
    if not solids.More():
        raise ValueError("STEP file contains no solid")
    solid = solids.Current()
    solids.Next()
    if solids.More():
        raise ValueError("STEP file contains multiple solids")
    check = BRepAlgoAPI_Check(solid, False, True)
    if check.HasErrors() or not check.IsValid() or not BRepCheck_Analyzer(solid).IsValid():
        raise ValueError("Imported STEP solid is invalid or self-intersects")
    faces = TopExp_Explorer(solid, TopAbs_FACE)
    count = 0
    while faces.More():
        count += 1
        faces.Next()
    if count != p_face_count:
        raise ValueError("STEP round trip changed the fitted face count")


def write_step(p_poles, p_breaks, p_path):
    """Replace the destination only after the exported solid passes verification."""
    p_path = Path(p_path)
    if "\x00" in str(p_path):
        raise ValueError("STEP destination contains a NUL byte")
    solid = _make_solid(p_poles, p_breaks)
    with TemporaryDirectory(dir=p_path.parent, prefix=".cpgeo-step-") as directory:
        file = Path(directory) / "solid.stp"
        # OCCT shares its STEP unit settings across writers in the same process.
        with _writer_lock:
            writer = STEPControl_Writer()
            previous_unit = Interface_Static.CVal_s("write.step.unit")
            try:
                Interface_Static.SetCVal_s("write.step.unit", "MM")
                writer.Model().SetLocalLengthUnit(1.0)
                if writer.Transfer(solid, STEPControl_ManifoldSolidBrep) != IFSelect_RetDone:
                    raise ValueError("STEP transfer failed")
                if writer.Write(str(file)) != IFSelect_RetDone:
                    raise OSError("STEP write failed")
                _validate_step(file, len(p_poles))
            finally:
                Interface_Static.SetCVal_s("write.step.unit", previous_unit)
        file.replace(p_path)
