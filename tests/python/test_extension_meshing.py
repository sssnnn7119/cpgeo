"""Reproduce the extension actuator surface inputs to the volume mesher."""

import numpy
import pytest
from model_data import cases_for

from cpgeo import CPGEO


def volume_pairs():
    """Pair the two walls of each recorded volume meshing request."""
    pairs = {}
    for path, options in cases_for("test_volume_mesh"):
        pair = options["pair"]
        wall = options["wall"]
        walls = pairs.setdefault(pair, {})
        if wall in walls or wall not in ("outer", "cavity"):
            raise ValueError(f"Invalid or duplicate {wall} in {pair}")
        walls[wall] = path, options["rebuild"]
    for pair, walls in pairs.items():
        if len(walls) != 2:
            raise ValueError(f"Expected outer and cavity for {pair}")
        outer, cavity = walls["outer"], walls["cavity"]
        yield pytest.param(
            (outer, cavity), id=f"{pair}-{outer[0].stem}-{cavity[0].stem}"
        )


@pytest.mark.parametrize("walls", list(volume_pairs()))
def test_volume_mesh(walls):
    """Check that Gmsh can tetrahedralize the wall between the two sampled shells."""
    gmsh = pytest.importorskip("gmsh", minversion="4.15")
    initialized = gmsh.isInitialized()
    if not initialized:
        gmsh.initialize(readConfigFiles=False, interruptible=False)
    previous = gmsh.model.getCurrent()
    gmsh.model.add(walls[0][0].stem)
    try:
        offset = 0
        loops = []
        for path, rebuild in walls:
            with CPGEO.load(path) as surface:
                if rebuild:
                    surface.reconstruct(
                        seed_size=1.0, smoothing_sweeps=4, matching_alpha=0.1
                    )
                points, faces = surface.sample_mesh(1.0, 2)

            tag = gmsh.model.addDiscreteEntity(2)
            nodes = numpy.arange(offset + 1, offset + 1 + len(points))
            gmsh.model.mesh.addNodes(2, tag, nodes, points.ravel())
            gmsh.model.mesh.addElementsByType(tag, 2, [], nodes[faces.ravel()])
            loops.append(gmsh.model.geo.addSurfaceLoop([tag]))
            offset += len(points)
        volume = gmsh.model.geo.addVolume(loops)
        gmsh.model.geo.synchronize()
        gmsh.model.mesh.generate(3)
        tetrahedra, _ = gmsh.model.mesh.getElementsByType(4, volume)
        assert len(tetrahedra) > 0
    finally:
        gmsh.model.remove()
        if initialized:
            gmsh.model.setCurrent(previous)
        else:
            gmsh.finalize()
