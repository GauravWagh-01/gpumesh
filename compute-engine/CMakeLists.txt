cmake_minimum_required(VERSION 3.20)
project(gpumesh_compute_engine VERSION 1.2.0 LANGUAGES CXX)

option(GPUMESH_BUILD_TESTS "Build GPUmesh C++ unit tests" ON)

add_library(gpumesh_core INTERFACE)
target_include_directories(gpumesh_core INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/core/include
)
target_compile_features(gpumesh_core INTERFACE cxx_std_20)

if(GPUMESH_BUILD_TESTS)
    enable_testing()
    add_executable(gpumesh_test_contracts
        ${CMAKE_CURRENT_SOURCE_DIR}/../tests/unit/test_contracts.cpp
    )
    target_link_libraries(gpumesh_test_contracts PRIVATE gpumesh_core)
    set_target_properties(gpumesh_test_contracts PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )
    if(MSVC)
        target_compile_options(gpumesh_test_contracts PRIVATE /W4 /permissive-)
    else()
        target_compile_options(gpumesh_test_contracts PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME gpumesh_test_contracts COMMAND gpumesh_test_contracts)
endif()
