"""Compile, link and run the public C++ API test against the installed wheel."""

import os
import subprocess
import sys
from importlib.metadata import distribution
from pathlib import Path
from tempfile import TemporaryDirectory

from cpgeo import CPGEO, _native


def main() -> None:
    """Build an independent CMake consumer using the wheel's exported target."""
    sdk = Path(distribution("cpgeo").locate_file("cpgeo")).resolve()
    source = Path(__file__).resolve().parents[1] / "cpp_api"
    libraries = (sdk / "lib", sdk.parent / "cpgeo.libs")
    env = os.environ.copy()
    search = {"win32": "PATH", "darwin": "DYLD_LIBRARY_PATH"}.get(
        sys.platform, "LD_LIBRARY_PATH"
    )
    paths = [str(path) for path in libraries if path.is_dir()]
    runtime = _native._gmsh_runtime()
    if runtime:
        paths.append(str(runtime.parent))
    if env.get(search):
        paths.append(env[search])
    env[search] = os.pathsep.join(paths)

    with TemporaryDirectory() as build:
        subprocess.run(
            [
                "cmake",
                "-G",
                "Ninja",
                "-S",
                source,
                "-B",
                build,
                "-DCMAKE_BUILD_TYPE=Release",
                f"-DSDK_PREFIX={sdk.as_posix()}",
            ],
            check=True,
            env=env,
        )
        subprocess.run(["cmake", "--build", build], check=True, env=env)
        executable = "consumer.exe" if sys.platform == "win32" else "consumer"
        name = "consumer.cpgeo"
        outputs = ["fitted.stp", "direct.stp"] if runtime else []
        subprocess.run(
            [Path(build) / executable, name, *outputs], cwd=build, check=True, env=env
        )
        for output in outputs:
            assert b"MANIFOLD_SOLID_BREP" in (Path(build) / output).read_bytes()
        with CPGEO.load(Path(build) / name) as loaded:
            state = loaded.snapshot()
            assert state.fixed_count == 2 and state.transforms.shape == (2, 3, 4)
            assert state.control_points.shape == (10, 3)


if __name__ == "__main__":
    main()
