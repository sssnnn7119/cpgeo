cmake_minimum_required(VERSION 3.16)
project(cpgeo LANGUAGES CXX)

find_package(Threads REQUIRED)
find_package(OpenMP QUIET COMPONENTS CXX)
file(GLOB_RECURSE kernel_sources CONFIGURE_DEPENDS "src/cpp/src/*.cpp")
add_library(cpgeo SHARED src/cpgeo.cpp ${kernel_sources})
target_compile_features(cpgeo PRIVATE cxx_std_20)
target_compile_definitions(cpgeo PRIVATE CPGEO_BUILDING_LIBRARY)
target_include_directories(cpgeo PUBLIC "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
                                        "$<INSTALL_INTERFACE:include>"
                                 PRIVATE src/cpp/include)
target_link_libraries(cpgeo PRIVATE Threads::Threads)
if(OpenMP_CXX_FOUND)
    target_link_libraries(cpgeo PRIVATE OpenMP::OpenMP_CXX)
endif()
set_target_properties(cpgeo PROPERTIES CXX_EXTENSIONS OFF CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN YES LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/lib"
    ARCHIVE_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/lib" RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/bin")
install(TARGETS cpgeo)
install(FILES include/cpgeo.h DESTINATION include)
include(cmake/StepBackend.cmake)
cpgeo_configure_step(cpgeo)
if(WIN32)
    set_target_properties(cpgeo PROPERTIES PREFIX "")
endif()
