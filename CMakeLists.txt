cmake_minimum_required(VERSION 3.16)
project(cpgeo LANGUAGES CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(CPGEO_ENABLE_OPENMP "Enable OpenMP acceleration when available" ON)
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
if(CPGEO_ENABLE_OPENMP)
    find_package(OpenMP QUIET COMPONENTS CXX)
endif()
file(GLOB_RECURSE kernel_sources CONFIGURE_DEPENDS "src/cpp/src/*.cpp")
add_library(cpgeo SHARED src/cpgeo.cpp ${kernel_sources})
add_library(CPGEO::cpgeo ALIAS cpgeo)
target_compile_features(cpgeo PRIVATE cxx_std_20)
target_compile_definitions(cpgeo PRIVATE CPGEO_BUILDING_LIBRARY)
target_include_directories(cpgeo PUBLIC "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
                                        "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
                                 PRIVATE src/cpp/include)
target_link_libraries(cpgeo PRIVATE Threads::Threads)
if(CPGEO_ENABLE_OPENMP AND OpenMP_CXX_FOUND)
    target_link_libraries(cpgeo PRIVATE OpenMP::OpenMP_CXX)
endif()
set_target_properties(cpgeo PROPERTIES CXX_EXTENSIONS OFF CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN YES)
if(MSVC)
    target_compile_options(cpgeo PRIVATE /utf-8 /EHsc)
endif()
install(TARGETS cpgeo EXPORT cpgeoTargets
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
install(FILES include/cpgeo.h DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(EXPORT cpgeoTargets NAMESPACE CPGEO:: DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/cpgeo")
configure_package_config_file(cmake/cpgeoConfig.cmake.in "${PROJECT_BINARY_DIR}/cpgeoConfig.cmake"
    INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/cpgeo")
install(FILES "${PROJECT_BINARY_DIR}/cpgeoConfig.cmake" DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/cpgeo")
if(WIN32)
    set_target_properties(cpgeo PROPERTIES PREFIX "")
endif()
