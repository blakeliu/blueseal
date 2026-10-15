cmake_minimum_required(VERSION 3.16)
project(blueseal_detector VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Compiler options
if(MSVC)
    add_compile_options(/W4 /utf-8 /EHsc /permissive-)
    add_compile_options("$<$<CONFIG:Release>:/O2>")
    add_compile_options("$<$<CONFIG:Debug>:/Od>")
    add_definitions(-D_CRT_SECURE_NO_WARNINGS -DNOMINMAX)
else()
    add_compile_options(-Wall -Wextra)
    add_compile_options("$<$<CONFIG:Release>:-O3>")
    add_compile_options("$<$<CONFIG:Debug>:-O0;-g>")
endif()

# Check cross-compilation or aarch64
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64" OR CMAKE_CROSSCOMPILING)
    set(IS_AARCH64 TRUE)
    add_link_options("-Wl,--allow-shlib-undefined")
else()
    set(IS_AARCH64 FALSE)
endif()

# Option for RKNN Backend (defaults ON)
option(ENABLE_RKNN "Enable Rockchip RKNN backend support" ON)

# OpenCV Configuration
if(IS_AARCH64 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/opencv/aarch64/lib/libopencv_core.so")
    message(STATUS "Cross-compiling for aarch64 using 3rdparty/opencv/aarch64")
    set(OpenCV_FOUND TRUE)
    set(OpenCV_INCLUDE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/opencv/aarch64/include/opencv4")
    set(OpenCV_LIB_DIR "${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/opencv/aarch64/lib")
    link_directories(${OpenCV_LIB_DIR})
    set(OpenCV_LIBS
        opencv_core
        opencv_imgproc
        opencv_dnn
        opencv_imgcodecs
        opencv_highgui
    )
else()
    if(NOT DEFINED OpenCV_DIR)
        if(DEFINED ENV{OpenCV_DIR})
            set(OpenCV_DIR "$ENV{OpenCV_DIR}")
        elseif(EXISTS "/home/tf/miniconda3/envs/mesh_cpp_env/lib/cmake/opencv4")
            set(OpenCV_DIR "/home/tf/miniconda3/envs/mesh_cpp_env/lib/cmake/opencv4")
        endif()
    endif()

    find_package(OpenCV REQUIRED)
    message(STATUS "Found OpenCV: ${OpenCV_VERSION} at ${OpenCV_INCLUDE_DIRS}")
endif()

# Core Library Sources
set(CORE_SOURCES
    src/cpp/src/utils.cpp
    src/cpp/src/engine.cpp
    src/cpp/src/opencv_engine.cpp
    src/cpp/src/rknn_engine.cpp
    src/cpp/src/detector.cpp
)

# RPATH configuration
set(DETECT_RPATH
    "$ORIGIN"
    "$ORIGIN/lib"
    "$ORIGIN/../lib"
    "$ORIGIN/../3rdparty/rknpu2/lib"
    "$ORIGIN/../3rdparty/rknpu2/lib/x86_64"
    "$ORIGIN/../3rdparty/rknpu2/lib/aarch64"
    "$ORIGIN/../3rdparty/opencv/aarch64/lib"
)
if(OpenCV_LIB_DIR)
    list(APPEND DETECT_RPATH "${OpenCV_LIB_DIR}")
endif()
string(REPLACE ";" ":" DETECT_RPATH_STR "${DETECT_RPATH}")

# 1. Dynamic Shared Library Target: blueseal (libblueseal.so)
add_library(blueseal SHARED ${CORE_SOURCES})

set_target_properties(blueseal PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION 1
    OUTPUT_NAME "blueseal"
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    POSITION_INDEPENDENT_CODE ON
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH "${DETECT_RPATH_STR}"
)

target_compile_definitions(blueseal PRIVATE BLUESEAL_BUILDING_DLL)

target_include_directories(blueseal
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/include>
        $<BUILD_INTERFACE:${OpenCV_INCLUDE_DIRS}>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/src
)

target_link_libraries(blueseal
    PUBLIC
        ${OpenCV_LIBS}
)

# 2. Static Library Target: blueseal_core (libblueseal_core.a)
add_library(blueseal_core STATIC ${CORE_SOURCES})

set_target_properties(blueseal_core PROPERTIES
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(blueseal_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/include>
        $<BUILD_INTERFACE:${OpenCV_INCLUDE_DIRS}>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/src
)

target_link_libraries(blueseal_core
    PUBLIC
        ${OpenCV_LIBS}
)

# RKNN Configuration
if(ENABLE_RKNN)
    message(STATUS "RKNN backend ENABLED")
    target_compile_definitions(blueseal PUBLIC ENABLE_RKNN)
    target_compile_definitions(blueseal_core PUBLIC ENABLE_RKNN)

    set(RKNN_INC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/rknpu2/include")
    target_include_directories(blueseal PRIVATE ${RKNN_INC_DIR})
    target_include_directories(blueseal_core PRIVATE ${RKNN_INC_DIR})

    if(IS_AARCH64)
        set(RKNN_LIB "${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/rknpu2/lib/aarch64/librknnrt.so")
    else()
        set(RKNN_LIB "${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/rknpu2/lib/x86_64/librknnrt.so")
    endif()

    if(EXISTS "${RKNN_LIB}")
        message(STATUS "Using RKNN Runtime Library: ${RKNN_LIB}")
        target_link_libraries(blueseal PUBLIC ${RKNN_LIB})
        target_link_libraries(blueseal_core PUBLIC ${RKNN_LIB})
    else()
        target_link_libraries(blueseal PUBLIC rknnrt)
        target_link_libraries(blueseal_core PUBLIC rknnrt)
    endif()
else()
    message(STATUS "RKNN backend DISABLED (OpenCV ONNX only)")
endif()

if(NOT MSVC)
    target_link_libraries(blueseal PUBLIC pthread dl)
    target_link_libraries(blueseal_core PUBLIC pthread dl)
endif()

# 3. Executable target: blueseal_detect (links dynamically to blueseal shared library)
add_executable(blueseal_detect
    src/cpp/main.cpp
)

target_include_directories(blueseal_detect
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/src
)

target_link_libraries(blueseal_detect
    PRIVATE
        blueseal
)

set_target_properties(blueseal_detect PROPERTIES
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH "${DETECT_RPATH_STR}"
)

# 4. Installation & Export Rules
include(GNUInstallDirs)

install(TARGETS blueseal blueseal_core blueseal_detect
    EXPORT bluesealTargets
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

install(DIRECTORY src/cpp/include/blueseal
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    FILES_MATCHING PATTERN "*.hpp"
)

install(EXPORT bluesealTargets
    FILE bluesealTargets.cmake
    NAMESPACE blueseal::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/blueseal
)

# Generate CMake package config files
include(CMakePackageConfigHelpers)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/bluesealConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY AnyNewerVersion
)

configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/bluesealConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/bluesealConfig.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/blueseal
)

install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/bluesealConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/bluesealConfigVersion.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/blueseal
)
