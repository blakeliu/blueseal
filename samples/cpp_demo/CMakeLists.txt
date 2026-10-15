cmake_minimum_required(VERSION 3.16)
project(blueseal_sample_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find OpenCV
find_package(OpenCV REQUIRED)

# Try find_package(blueseal) first
find_package(blueseal QUIET)

add_executable(blueseal_sample_cpp main.cpp)

if(TARGET blueseal::blueseal)
    message(STATUS "[Sample] Using CMake-installed blueseal::blueseal target")
    target_link_libraries(blueseal_sample_cpp PRIVATE blueseal::blueseal ${OpenCV_LIBS})
else()
    message(STATUS "[Sample] Fallback to local SDK path for blueseal")
    # Search local include directories
    target_include_directories(blueseal_sample_cpp PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../../src/cpp/include
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${OpenCV_INCLUDE_DIRS}
    )

    # Search local library
    find_library(BLUESEAL_LIB blueseal
        HINTS
            ${CMAKE_CURRENT_SOURCE_DIR}/../../build
            ${CMAKE_CURRENT_SOURCE_DIR}/../../build_aarch64
            ${CMAKE_CURRENT_SOURCE_DIR}/../lib
    )

    if(BLUESEAL_LIB)
        message(STATUS "[Sample] Found BlueSeal dynamic library: ${BLUESEAL_LIB}")
        target_link_libraries(blueseal_sample_cpp PRIVATE ${BLUESEAL_LIB} ${OpenCV_LIBS})
    else()
        message(FATAL_ERROR "[Sample] libblueseal.so not found! Please build blueseal first.")
    endif()
endif()

# Set RPATH so sample binary can find libblueseal.so and dependency libraries
set_target_properties(blueseal_sample_cpp PROPERTIES
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH "$ORIGIN:$ORIGIN/../lib:$ORIGIN/../../../build:$ORIGIN/../../../build_aarch64:$ORIGIN/../../../3rdparty/rknpu2/lib/x86_64:$ORIGIN/../../../3rdparty/rknpu2/lib/aarch64"
)
