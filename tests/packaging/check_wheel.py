"""Check native wheel tags and reject foreign or missing CPGEO libraries."""

import sys
from email.parser import Parser
from pathlib import Path
from zipfile import ZipFile

from packaging.requirements import Requirement
from packaging.utils import parse_wheel_filename


def check_wheel(path):
    """Validate one Python-independent platform wheel and its native binary format.

    Args:
        path: Built or repaired CPGEO wheel archive.
    """
    project, _version, _build, tags = parse_wheel_filename(path.name)
    assert project == "cpgeo", project
    assert all(
        tag.interpreter == "py3" and tag.abi == "none" and tag.platform != "any"
        for tag in tags
    ), tags
    platform = next(iter(tags)).platform
    if platform.startswith("win"):
        filename, signatures = "cpgeo.dll", (b"MZ",)
        gmsh_library = b"gmsh-4.15.dll"
    elif platform.startswith("macosx"):
        filename, signatures = (
            "libcpgeo.dylib",
            (b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf", b"\xca\xfe\xba\xbe"),
        )
        gmsh_library = b"libgmsh.4.15.dylib"
    else:
        filename, signatures = "libcpgeo.so", (b"\x7fELF",)
        gmsh_library = b"libgmsh.so.4.15"
    with ZipFile(path) as archive:
        members = set(archive.namelist())
        assert not any(
            Path(name).name.lower().startswith(("gmsh", "libgmsh")) for name in members
        ), "Gmsh must come from its own distribution"
        if platform.startswith("macosx"):
            assert not any(Path(name).name.startswith("libomp") for name in members), (
                "macOS wheels must use standard C++ threads alongside PyTorch"
            )
        assert {"cpgeo/_bindings.py", "cpgeo/_native.py"} <= members, (
            "Missing ctypes bindings"
        )
        assert members.isdisjoint({"cpgeo/cpgeomodel.py", "cpgeo/capi.py"}), (
            "Legacy module in wheel staging"
        )
        metadata_path = next(
            name for name in archive.namelist() if name.endswith(".dist-info/WHEEL")
        )
        metadata = Parser().parsestr(archive.read(metadata_path).decode())
        assert metadata["Root-Is-Purelib"] == "false"
        package = Parser().parsestr(
            archive.read(metadata_path.removesuffix("WHEEL") + "METADATA").decode()
        )
        assert "step" not in package.get_all("Provides-Extra", [])
        dependencies = {
            req.name: req
            for req in map(Requirement, package.get_all("Requires-Dist", []))
        }
        assert "cadquery-ocp" not in dependencies
        gmsh = dependencies["gmsh"]
        assert str(gmsh.specifier) == "==4.15.2" and gmsh.marker is not None
        for system, machine, required in (
            ("linux", "x86_64", True),
            ("linux", "aarch64", False),
            ("win32", "AMD64", True),
            ("win32", "ARM64", False),
            ("darwin", "arm64", True),
        ):
            env = {"sys_platform": system, "platform_machine": machine}
            assert gmsh.marker.evaluate(env) == required, (gmsh, env)
        library_names = {"libcpgeo.so", "libcpgeo.dylib", "cpgeo.dll"}
        native_files = {
            name for name in members if name.rsplit("/", 1)[-1] in library_names
        }
        assert native_files == {"cpgeo/lib/" + filename}, native_files
        binary = archive.read("cpgeo/lib/" + filename)
        assert binary.startswith(signatures)
        if not platform.endswith(("_aarch64", "win_arm64")):
            assert gmsh_library in binary, f"Missing dependency on {gmsh_library!r}"
        if platform.startswith("win"):
            assert "cpgeo/lib/cpgeo.lib" in members, "Missing Windows import library"
    print(f"Wheel OK: {path.name}")


if __name__ == "__main__":
    for argument in sys.argv[1:]:
        check_wheel(Path(argument))
