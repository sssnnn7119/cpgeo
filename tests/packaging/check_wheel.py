"""Check native wheel tags and reject foreign or missing CPGEO libraries."""

import sys
from email.parser import Parser
from pathlib import Path
from zipfile import ZipFile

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
    elif platform.startswith("macosx"):
        filename, signatures = (
            "libcpgeo.dylib",
            (b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf", b"\xca\xfe\xba\xbe"),
        )
    else:
        filename, signatures = "libcpgeo.so", (b"\x7fELF",)
    with ZipFile(path) as archive:
        members = set(archive.namelist())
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
        library_names = {"libcpgeo.so", "libcpgeo.dylib", "cpgeo.dll"}
        native_files = {
            name for name in members if name.rsplit("/", 1)[-1] in library_names
        }
        assert native_files == {"cpgeo/lib/" + filename}, native_files
        assert archive.read("cpgeo/lib/" + filename).startswith(signatures)
        if platform.startswith("win"):
            assert "cpgeo/lib/cpgeo.lib" in members, "Missing Windows import library"
    print(f"Wheel OK: {path.name}")


if __name__ == "__main__":
    for argument in sys.argv[1:]:
        check_wheel(Path(argument))
