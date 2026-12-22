cmake_minimum_required(VERSION 3.20)
project(gpumesh_compute_engine VERSION 0.1.0 LANGUAGES CXX)

option(GPUMESH_BUILD_TESTS "Build GPUmesh unit and simulation tests" ON)

add_library(gpumesh_core INTERFACE)
target_include_directories(gpumesh_core
    INTERFACE
        "${CMAKE_CURRENT_SOURCE_DIR}/core/include"
)
target_compile_features(gpumesh_core INTERFACE cxx_std_20)

function(gpumesh_apply_warnings target_name)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /permissive-)
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endfunction()

find_package(Threads REQUIRED)

# Mock compute backend (CPU-only simulation, Milestone 2)
add_library(gpumesh_mock_backend STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/core/src/mock_backend.cpp"
)
target_link_libraries(gpumesh_mock_backend PUBLIC gpumesh_core)
target_compile_features(gpumesh_mock_backend PUBLIC cxx_std_20)
gpumesh_apply_warnings(gpumesh_mock_backend)

# P2P TCP binary transport (Winsock2 on Windows, POSIX sockets elsewhere)
add_library(gpumesh_transport STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/synchronization/src/tcp_transport.cpp"
)
target_include_directories(gpumesh_transport
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/synchronization/include"
)
target_link_libraries(gpumesh_transport PUBLIC gpumesh_core Threads::Threads)
if(WIN32)
    target_link_libraries(gpumesh_transport PUBLIC ws2_32)
endif()
target_compile_features(gpumesh_transport PUBLIC cxx_std_20)
gpumesh_apply_warnings(gpumesh_transport)

# Worker node runtime
add_library(gpumesh_worker_lib STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/worker/src/worker_node.cpp"
)
target_include_directories(gpumesh_worker_lib
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/worker/include"
)
target_link_libraries(gpumesh_worker_lib PUBLIC gpumesh_core gpumesh_transport Threads::Threads)
target_compile_features(gpumesh_worker_lib PUBLIC cxx_std_20)
gpumesh_apply_warnings(gpumesh_worker_lib)

# Worker Manager & pipeline scheduler
add_library(gpumesh_scheduler_lib STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/scheduler/src/worker_manager.cpp"
)
target_include_directories(gpumesh_scheduler_lib
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/scheduler/include"
)
target_link_libraries(gpumesh_scheduler_lib PUBLIC gpumesh_core Threads::Threads)
target_compile_features(gpumesh_scheduler_lib PUBLIC cxx_std_20)
gpumesh_apply_warnings(gpumesh_scheduler_lib)

# Standalone mock worker process executable
add_executable(gpumesh_mock_worker
    "${CMAKE_CURRENT_SOURCE_DIR}/worker/src/mock_worker_main.cpp"
)
target_link_libraries(gpumesh_mock_worker PRIVATE gpumesh_worker_lib gpumesh_mock_backend)
target_compile_features(gpumesh_mock_worker PRIVATE cxx_std_20)
gpumesh_apply_warnings(gpumesh_mock_worker)

if(GPUMESH_BUILD_TESTS)
    enable_testing()

    add_executable(gpumesh_test_contracts
        "${CMAKE_CURRENT_SOURCE_DIR}/../tests/unit/test_contracts.cpp"
    )
    target_link_libraries(gpumesh_test_contracts PRIVATE gpumesh_core)
    gpumesh_apply_warnings(gpumesh_test_contracts)
    add_test(NAME gpumesh_test_contracts COMMAND gpumesh_test_contracts)

    add_executable(gpumesh_test_mock_backend
        "${CMAKE_CURRENT_SOURCE_DIR}/../tests/unit/test_mock_backend.cpp"
    )
    target_link_libraries(gpumesh_test_mock_backend PRIVATE gpumesh_mock_backend Threads::Threads)
    gpumesh_apply_warnings(gpumesh_test_mock_backend)
    add_test(NAME gpumesh_test_mock_backend COMMAND gpumesh_test_mock_backend)

    add_executable(gpumesh_test_four_worker_sim
        "${CMAKE_CURRENT_SOURCE_DIR}/../tests/simulation/test_four_worker_sim.cpp"
    )
    target_link_libraries(gpumesh_test_four_worker_sim
        PRIVATE
            gpumesh_worker_lib
            gpumesh_mock_backend
            gpumesh_scheduler_lib
            Threads::Threads
    )
    gpumesh_apply_warnings(gpumesh_test_four_worker_sim)
    add_test(NAME gpumesh_test_four_worker_sim COMMAND gpumesh_test_four_worker_sim)
endif()
