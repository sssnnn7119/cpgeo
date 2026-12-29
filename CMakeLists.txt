cmake_minimum_required(VERSION 3.20)
project(cpgeo LANGUAGES C CXX)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(CPGEO_ENABLE_OPENMP "Enable OpenMP acceleration when available" ON)
option(CPGEO_BUILD_CAPI "Build the public C99 shared library" ON)

if(NOT DEFINED CMAKE_LIBRARY_OUTPUT_DIRECTORY)
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/lib")
endif()
if(NOT DEFINED CMAKE_RUNTIME_OUTPUT_DIRECTORY)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/bin")
endif()
if(NOT DEFINED CMAKE_ARCHIVE_OUTPUT_DIRECTORY)
    set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/lib")
endif()

find_package(Threads REQUIRED)
include(cmake/find_gmsh.cmake)
file(GLOB_RECURSE kernel_sources CONFIGURE_DEPENDS "src/kernel/*.cpp")
add_library(cpgeo_kernel STATIC ${kernel_sources})
target_compile_features(cpgeo_kernel PUBLIC cxx_std_20)
target_include_directories(cpgeo_kernel PUBLIC src/include)
target_link_libraries(cpgeo_kernel PUBLIC Threads::Threads)
if(TARGET Gmsh::gmsh)
    target_link_libraries(cpgeo_kernel PRIVATE Gmsh::gmsh)
    target_compile_definitions(cpgeo_kernel PRIVATE CPGEO_WITH_GMSH=1)
endif()
set_target_properties(cpgeo_kernel PROPERTIES POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)
if(CPGEO_ENABLE_OPENMP)
    find_package(OpenMP QUIET COMPONENTS CXX)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(cpgeo_kernel PRIVATE OpenMP::OpenMP_CXX)
    endif()
endif()
if(MSVC)
    target_compile_options(cpgeo_kernel PUBLIC /utf-8 /EHsc)
endif()

if(CPGEO_BUILD_CAPI)
    include(GNUInstallDirs)
    add_library(cpgeo_capi SHARED src/cpgeo.cpp)
    add_library(CPGEO::capi ALIAS cpgeo_capi)
    target_link_libraries(cpgeo_capi PRIVATE cpgeo_kernel)
    target_compile_definitions(cpgeo_capi PRIVATE CPGEO_BUILDING_LIBRARY)
    target_include_directories(cpgeo_capi PUBLIC
        "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
    set_target_properties(cpgeo_capi PROPERTIES OUTPUT_NAME cpgeo EXPORT_NAME capi
        CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)
    if(WIN32)
        set_target_properties(cpgeo_capi PROPERTIES PREFIX "")
    endif()

    add_library(cpgeo_cpp INTERFACE)
    add_library(CPGEO::cpp ALIAS cpgeo_cpp)
    target_compile_features(cpgeo_cpp INTERFACE cxx_std_20)
    target_link_libraries(cpgeo_cpp INTERFACE CPGEO::capi)
    set_target_properties(cpgeo_cpp PROPERTIES EXPORT_NAME cpp)
    if(MSVC)
        target_compile_options(cpgeo_cpp INTERFACE /utf-8 /EHsc)
    endif()

    set(cpgeo_export_file cpgeoConfig.cmake)
    if(CPGEO_PYTHON_PACKAGE AND TARGET Gmsh::gmsh AND UNIX)
        # From cpgeo/lib to the Gmsh wheel's lib directory for a virtual
        # environment, pip --target and installations using lib64.
        set(gmsh_relative_dirs ../../../.. ../../lib ../../../../../lib)
        if(APPLE)
            set(origin "@loader_path")
        else()
            set(origin "$ORIGIN")
            set(cpgeo_export_file cpgeoTargets.cmake)
            configure_file(cmake/cpgeoConfig.cmake.in cpgeoConfig.cmake @ONLY)
            install(FILES "${CMAKE_CURRENT_BINARY_DIR}/cpgeoConfig.cmake"
                DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/cpgeo")
        endif()
        foreach(relative_dir IN LISTS gmsh_relative_dirs)
            set_property(TARGET cpgeo_capi APPEND PROPERTY INSTALL_RPATH "${origin}/${relative_dir}")
        endforeach()
    endif()

    install(TARGETS cpgeo_capi cpgeo_cpp EXPORT cpgeoTargets
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
    install(FILES include/cpgeo.h include/cpgeo.hpp DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
    install(DIRECTORY include/cpgeo DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}" FILES_MATCHING PATTERN "*.hpp")
    install(EXPORT cpgeoTargets FILE "${cpgeo_export_file}" NAMESPACE CPGEO::
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/cpgeo")
endif()

option(CPGEO_BUILD_EXAMPLES "Build the C++ API example" OFF)
if(CPGEO_BUILD_EXAMPLES AND CPGEO_BUILD_CAPI)
    add_executable(example_cpgeo_cpp example/cpp/basic.cpp)
    target_link_libraries(example_cpgeo_cpp PRIVATE CPGEO::cpp)
endif()

include(CTest)
if(WIN32 AND TARGET Gmsh::gmsh AND (BUILD_TESTING OR CPGEO_BUILD_EXAMPLES))
    # Native tests and examples share one runtime directory. Wheel builds
    # resolve the DLL from the installed Gmsh distribution instead.
    get_property(multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
    set(runtime_dir "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")
    if(multi_config)
        string(APPEND runtime_dir "/$<CONFIG>")
    endif()
    add_custom_command(TARGET cpgeo_kernel POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${runtime_dir}"
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different "$<TARGET_FILE:Gmsh::gmsh>" "${runtime_dir}"
        VERBATIM)
endif()
if(BUILD_TESTING)
    add_subdirectory(tests)
    if(CPGEO_BUILD_CAPI)
        add_executable(test_cpgeo_cpp_api tests/cpp_api/test_api.cpp)
        target_link_libraries(test_cpgeo_cpp_api PRIVATE CPGEO::cpp)
        if(TARGET Gmsh::gmsh)
            add_test(NAME cpgeo_cpp_api COMMAND test_cpgeo_cpp_api consumer.cpgeo fitted.stp direct.stp)
        else()
            add_test(NAME cpgeo_cpp_api COMMAND test_cpgeo_cpp_api consumer.cpgeo)
        endif()
        set_tests_properties(cpgeo_cpp_api PROPERTIES LABELS cpp_api ENVIRONMENT "OMP_NUM_THREADS=1")
    endif()
endif()
