# Prefer an explicit target SDK. Otherwise the Python wheel provides the same
# C header and shared library under its installation prefix.
if(TARGET Gmsh::gmsh)
    return()
endif()

if(WIN32)
    set(_gmsh_name gmsh-4.15.dll)
elseif(APPLE)
    set(_gmsh_name libgmsh.4.15.dylib)
else()
    set(_gmsh_name libgmsh.so.4.15)
endif()

if(NOT GMSH_ROOT)
    set(GMSH_ROOT "$ENV{GMSH_ROOT}")
endif()
if(GMSH_ROOT OR GMSH_INCLUDE_DIR OR GMSH_LIBRARY OR GMSH_IMPLIB)
    set(_gmsh_explicit TRUE)
elseif(NOT CMAKE_CROSSCOMPILING)
    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        # Query the distribution metadata without loading the library. PEP 517
        # places build requirements in a temporary prefix outside sys.prefix.
        execute_process(
            COMMAND "${Python3_EXECUTABLE}" -c
                "from importlib.metadata import files
from pathlib import Path
print(next(Path(f.locate()).resolve().parents[1].as_posix() for f in files('gmsh') if f.name == 'gmshc.h'))"
            OUTPUT_VARIABLE _gmsh_prefix OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
        # Keep ephemeral build environment paths out of the CMake cache.
        if(_gmsh_prefix AND EXISTS "${_gmsh_prefix}/include/gmshc.h" AND EXISTS "${_gmsh_prefix}/lib/${_gmsh_name}")
            set(GMSH_INCLUDE_DIR "${_gmsh_prefix}/include")
            set(GMSH_LIBRARY "${_gmsh_prefix}/lib/${_gmsh_name}")
            if(WIN32)
                set(GMSH_IMPLIB "${_gmsh_prefix}/lib/gmsh.dll.lib")
            endif()
        endif()
    endif()
endif()

if(GMSH_ROOT)
    set(_gmsh_scope NO_DEFAULT_PATH)
endif()
# Keep manual cache overrides separate from results discovered for this prefix.
if(NOT GMSH_INCLUDE_DIR)
    unset(_gmsh_include CACHE)
    find_path(_gmsh_include gmshc.h HINTS "${GMSH_ROOT}" PATH_SUFFIXES include ${_gmsh_scope})
    set(GMSH_INCLUDE_DIR "${_gmsh_include}")
endif()
if(NOT GMSH_LIBRARY)
    unset(_gmsh_library CACHE)
    find_file(_gmsh_library "${_gmsh_name}" HINTS "${GMSH_ROOT}" PATH_SUFFIXES lib lib64 bin ${_gmsh_scope})
    set(GMSH_LIBRARY "${_gmsh_library}")
endif()
if(WIN32 AND NOT GMSH_IMPLIB)
    unset(_gmsh_implib CACHE)
    find_file(_gmsh_implib NAMES gmsh.dll.lib gmsh.lib libgmsh.dll.a
        HINTS "${GMSH_ROOT}" PATH_SUFFIXES lib bin ${_gmsh_scope})
    set(GMSH_IMPLIB "${_gmsh_implib}")
endif()

if(NOT EXISTS "${GMSH_INCLUDE_DIR}/gmshc.h" OR NOT EXISTS "${GMSH_LIBRARY}"
   OR (WIN32 AND NOT EXISTS "${GMSH_IMPLIB}"))
    # Gmsh 4.15 publishes ARM64 Python wheels only for macOS.
    if(NOT _gmsh_explicit AND CMAKE_SYSTEM_NAME MATCHES "^(Linux|Windows)$"
       AND "${CMAKE_SYSTEM_PROCESSOR};${CMAKE_GENERATOR_PLATFORM};${CMAKE_CXX_COMPILER_ARCHITECTURE_ID}"
           MATCHES "(^|;)(aarch64|arm64|ARM64)(;|$)")
        message(STATUS "Building CPGEO without STEP export. Set GMSH_ROOT to enable Gmsh on ARM64.")
        return()
    endif()
    message(FATAL_ERROR "Gmsh 4.15 SDK required. Set GMSH_ROOT or select a Python3_EXECUTABLE with gmsh installed.")
endif()

file(STRINGS "${GMSH_INCLUDE_DIR}/gmshc.h" _gmsh_version REGEX "^#define GMSH_API_VERSION \"4[.]15[.]")
if(NOT _gmsh_version)
    message(FATAL_ERROR "Expected Gmsh 4.15 C API in ${GMSH_INCLUDE_DIR}/gmshc.h")
endif()
add_library(Gmsh::gmsh SHARED IMPORTED)
set_target_properties(Gmsh::gmsh PROPERTIES
    IMPORTED_LOCATION "${GMSH_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${GMSH_INCLUDE_DIR}")
if(WIN32)
    set_target_properties(Gmsh::gmsh PROPERTIES IMPORTED_IMPLIB "${GMSH_IMPLIB}"
        INTERFACE_COMPILE_DEFINITIONS GMSH_DLL)
endif()
message(STATUS "Using Gmsh C API: ${GMSH_LIBRARY}")
