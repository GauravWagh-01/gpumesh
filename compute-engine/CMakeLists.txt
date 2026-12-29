cmake_minimum_required(VERSION 3.20)
project(gpumesh_compute_engine VERSION 0.1.0 LANGUAGES CXX)

option(GPUMESH_BUILD_TESTS "Build GPUmesh unit and simulation tests" ON)
option(GPUMESH_ENABLE_LLAMA_CPP "Enable the live llama.cpp backend (requires a local llama.cpp clone and prebuilt libraries)" OFF)
option(GPUMESH_ENABLE_CUDA "Enable CUDA device probing/offload support (dynamic CUDA driver probe; forwards GGML_CUDA to llama.cpp)" OFF)
option(GPUMESH_ENABLE_VULKAN "Enable Vulkan device probing/offload support (dynamic Vulkan loader probe; forwards GGML_VULKAN to llama.cpp)" OFF)
option(GPUMESH_ENABLE_GRPC "Enable C++ gRPC++/Protobuf control-plane client for Spring Boot NodeEnrollment/NodeControl" ON)
set(GPUMESH_LLAMA_CPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/llama.cpp"
    CACHE PATH "Path to a local llama.cpp clone")
set(GPUMESH_LLAMA_CPP_BUILD_DIR "${GPUMESH_LLAMA_CPP_DIR}/build"
    CACHE PATH "Path to the prebuilt llama.cpp CMake build directory")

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

# On Windows, copy the matching MSYS2 runtime DLLs next to the built executables.
# This prevents executables from loading an older libstdc++ from another directory
# earlier on PATH (for example Git for Windows' ucrt64/bin), which causes
# "Entry Point Not Found" errors when tests or tools are run directly from Explorer.
if(WIN32 AND MINGW)
    get_filename_component(_gpumesh_mingw_bin "${CMAKE_CXX_COMPILER}" DIRECTORY)
    set(_gpumesh_runtime_dlls "")
    foreach(_gpumesh_dll_name libstdc++-6.dll libgcc_s_seh-1.dll libwinpthread-1.dll libgomp-1.dll)
        if(EXISTS "${_gpumesh_mingw_bin}/${_gpumesh_dll_name}")
            list(APPEND _gpumesh_runtime_dlls "${_gpumesh_mingw_bin}/${_gpumesh_dll_name}")
        endif()
    endforeach()
    if(_gpumesh_runtime_dlls)
        add_custom_target(gpumesh_copy_runtime_dlls ALL
            COMMAND ${CMAKE_COMMAND} -E copy_if_different ${_gpumesh_runtime_dlls} "${CMAKE_BINARY_DIR}"
            COMMENT "Copying MinGW runtime DLLs to ${CMAKE_BINARY_DIR}"
            VERBATIM
        )
    endif()
endif()

# Continuous batching scheduler (v2-M4, FIRST-owned)
add_library(gpumesh_execution STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/core/src/batch_scheduler.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/core/src/paged_kv_allocator.cpp"
)
target_link_libraries(gpumesh_execution PUBLIC gpumesh_core)
target_compile_features(gpumesh_execution PUBLIC cxx_std_20)
gpumesh_apply_warnings(gpumesh_execution)

# Mock compute backend (CPU-only simulation, Milestone 2)
add_library(gpumesh_mock_backend STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/core/src/mock_backend.cpp"
)
target_link_libraries(gpumesh_mock_backend PUBLIC gpumesh_core gpumesh_execution)
target_compile_features(gpumesh_mock_backend PUBLIC cxx_std_20)
gpumesh_apply_warnings(gpumesh_mock_backend)

# P2P TCP binary transport (Winsock2 on Windows, POSIX sockets elsewhere)
add_library(gpumesh_transport STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/synchronization/src/tcp_transport.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/synchronization/src/mtls_transport.cpp"
)
target_include_directories(gpumesh_transport
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/synchronization/include"
)
target_link_libraries(gpumesh_transport
    PUBLIC
        gpumesh_core
        Threads::Threads
    PRIVATE
        gpumesh_model_loader
)
if(WIN32)
    target_link_libraries(gpumesh_transport PUBLIC ws2_32 PRIVATE bcrypt)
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
target_link_libraries(gpumesh_worker_lib PUBLIC gpumesh_core gpumesh_execution gpumesh_transport Threads::Threads)
target_compile_features(gpumesh_worker_lib PUBLIC cxx_std_20)
gpumesh_apply_warnings(gpumesh_worker_lib)

# Worker Manager & Session Coordinator (Milestones 2 & 3)
add_library(gpumesh_scheduler_lib STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/scheduler/src/worker_manager.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/scheduler/src/session_coordinator.cpp"
)
target_include_directories(gpumesh_scheduler_lib
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/scheduler/include"
)
target_link_libraries(gpumesh_scheduler_lib PUBLIC gpumesh_core Threads::Threads)
target_compile_features(gpumesh_scheduler_lib PUBLIC cxx_std_20)
gpumesh_apply_warnings(gpumesh_scheduler_lib)

# GGUF header parser, SHA-256, and two-pass manifest generator (Milestone 3)
add_library(gpumesh_model_loader STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/model-loader/src/sha256.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/model-loader/src/architecture_registry.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/model-loader/src/gguf_manifest.cpp"
)
target_include_directories(gpumesh_model_loader
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/model-loader/include"
)
target_link_libraries(gpumesh_model_loader PUBLIC gpumesh_core)
target_compile_features(gpumesh_model_loader PUBLIC cxx_std_20)
gpumesh_apply_warnings(gpumesh_model_loader)

# Worker local global/ + layers/ artifact cache manager (Milestone 3)
add_library(gpumesh_artifact_cache STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/model-sharding/src/artifact_cache.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/model-sharding/src/artifact_mtls_client.cpp"
)
target_include_directories(gpumesh_artifact_cache
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/model-sharding/include"
)
target_link_libraries(gpumesh_artifact_cache PUBLIC gpumesh_core gpumesh_model_loader gpumesh_transport)
target_compile_features(gpumesh_artifact_cache PUBLIC cxx_std_20)
gpumesh_apply_warnings(gpumesh_artifact_cache)

# Milestone 4 llama.cpp adapter & Synthetic Local GGUF shard loader (ADR-018 / ADR-023)
add_library(gpumesh_llama_cpp_adapter STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/core/src/gpu_capabilities.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/adapters/llama-cpp/src/synthetic_gguf_loader.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/adapters/llama-cpp/src/llama_cpp_backend.cpp"
)
target_include_directories(gpumesh_llama_cpp_adapter
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/adapters/llama-cpp/include"
)
target_link_libraries(gpumesh_llama_cpp_adapter PUBLIC gpumesh_core gpumesh_model_loader)
target_compile_features(gpumesh_llama_cpp_adapter PUBLIC cxx_std_20)
gpumesh_apply_warnings(gpumesh_llama_cpp_adapter)

# v2-M3 GPU backend probing options (dynamic runtime loading, graceful CPU fallback).
set(GPUMESH_LLAMA_CPP_GPU_ARGS "")
if(GPUMESH_ENABLE_CUDA)
    target_compile_definitions(gpumesh_llama_cpp_adapter PUBLIC GPUMESH_ENABLE_CUDA=1)
    list(APPEND GPUMESH_LLAMA_CPP_GPU_ARGS "-DGGML_CUDA=ON")
endif()
if(GPUMESH_ENABLE_VULKAN)
    target_compile_definitions(gpumesh_llama_cpp_adapter PUBLIC GPUMESH_ENABLE_VULKAN=1)
    list(APPEND GPUMESH_LLAMA_CPP_GPU_ARGS "-DGGML_VULKAN=ON")
endif()
if(NOT WIN32)
    target_link_libraries(gpumesh_llama_cpp_adapter PUBLIC ${CMAKE_DL_LIBS})
endif()

if((GPUMESH_ENABLE_CUDA OR GPUMESH_ENABLE_VULKAN) AND EXISTS "${GPUMESH_LLAMA_CPP_DIR}/CMakeLists.txt")
    # Forward GPU backend options to a llama.cpp rebuild (GGML_CUDA / GGML_VULKAN).
    add_custom_target(gpumesh_llama_cpp_gpu_rebuild
        COMMAND ${CMAKE_COMMAND} -S "${GPUMESH_LLAMA_CPP_DIR}" -B "${GPUMESH_LLAMA_CPP_BUILD_DIR}" ${GPUMESH_LLAMA_CPP_GPU_ARGS}
        COMMAND ${CMAKE_COMMAND} --build "${GPUMESH_LLAMA_CPP_BUILD_DIR}" --config Release -j 4
        COMMENT "Rebuilding llama.cpp with forwarded GPU options (${GPUMESH_LLAMA_CPP_GPU_ARGS})"
        VERBATIM)
endif()

if(GPUMESH_ENABLE_LLAMA_CPP)
    get_filename_component(GPUMESH_LLAMA_CPP_DIR "${GPUMESH_LLAMA_CPP_DIR}" ABSOLUTE)
    get_filename_component(GPUMESH_LLAMA_CPP_BUILD_DIR "${GPUMESH_LLAMA_CPP_BUILD_DIR}" ABSOLUTE)

    if(NOT EXISTS "${GPUMESH_LLAMA_CPP_DIR}/include/llama.h")
        message(FATAL_ERROR
            "GPUMESH_ENABLE_LLAMA_CPP=ON but llama.h was not found under "
            "'${GPUMESH_LLAMA_CPP_DIR}/include'. Set GPUMESH_LLAMA_CPP_DIR to a local llama.cpp clone.")
    endif()

    # Pinned static libraries from the llama.cpp CPU build (M4_LLAMA_CPP_DESIGN.md Section 6).
    set(GPUMESH_LLAMA_CPP_LIBRARIES
        "${GPUMESH_LLAMA_CPP_BUILD_DIR}/src/libllama.a"
        "${GPUMESH_LLAMA_CPP_BUILD_DIR}/ggml/src/ggml.a"
        "${GPUMESH_LLAMA_CPP_BUILD_DIR}/ggml/src/ggml-cpu.a"
        "${GPUMESH_LLAMA_CPP_BUILD_DIR}/ggml/src/ggml-base.a"
    )
    foreach(_gpumesh_llama_lib IN LISTS GPUMESH_LLAMA_CPP_LIBRARIES)
        if(NOT EXISTS "${_gpumesh_llama_lib}")
            message(FATAL_ERROR
                "GPUMESH_ENABLE_LLAMA_CPP=ON but prebuilt library '${_gpumesh_llama_lib}' was not found. "
                "Build llama.cpp first (docs/architecture/M4_LLAMA_CPP_DESIGN.md Section 6) or set "
                "GPUMESH_LLAMA_CPP_BUILD_DIR.")
        endif()
    endforeach()

    # If llama.cpp was rebuilt with forwarded GPU options, link the matching backend archives.
    if(GPUMESH_ENABLE_CUDA)
        foreach(_gpumesh_gpu_lib
            "${GPUMESH_LLAMA_CPP_BUILD_DIR}/ggml/src/ggml-cuda/libggml-cuda.a")
            if(EXISTS "${_gpumesh_gpu_lib}")
                list(APPEND GPUMESH_LLAMA_CPP_LIBRARIES "${_gpumesh_gpu_lib}")
            endif()
        endforeach()
    endif()
    if(GPUMESH_ENABLE_VULKAN)
        set(_gpumesh_vk_lib_found FALSE)
        foreach(_gpumesh_gpu_lib
            "${GPUMESH_LLAMA_CPP_BUILD_DIR}/ggml/src/ggml-vulkan/ggml-vulkan.a"
            "${GPUMESH_LLAMA_CPP_BUILD_DIR}/ggml/src/ggml-vulkan/libggml-vulkan.a")
            if(EXISTS "${_gpumesh_gpu_lib}" AND NOT _gpumesh_vk_lib_found)
                list(APPEND GPUMESH_LLAMA_CPP_LIBRARIES "${_gpumesh_gpu_lib}")
                set(_gpumesh_vk_lib_found TRUE)
            endif()
        endforeach()
        if(_gpumesh_vk_lib_found)
            find_library(GPUMESH_VULKAN_LIB NAMES vulkan-1 vulkan)
            if(GPUMESH_VULKAN_LIB)
                list(APPEND GPUMESH_LLAMA_CPP_LIBRARIES "${GPUMESH_VULKAN_LIB}")
            endif()
            find_library(GPUMESH_SHADERC_LIB NAMES shaderc_shared shaderc_combined)
            if(GPUMESH_SHADERC_LIB)
                list(APPEND GPUMESH_LLAMA_CPP_LIBRARIES "${GPUMESH_SHADERC_LIB}")
            endif()
        endif()
    endif()

    target_compile_definitions(gpumesh_llama_cpp_adapter PUBLIC GPUMESH_ENABLE_LLAMA_CPP=1)
    target_include_directories(gpumesh_llama_cpp_adapter PUBLIC
        "${GPUMESH_LLAMA_CPP_DIR}/include"
        "${GPUMESH_LLAMA_CPP_DIR}/ggml/include"
    )
    target_link_libraries(gpumesh_llama_cpp_adapter PUBLIC ${GPUMESH_LLAMA_CPP_LIBRARIES})
    if(GPUMESH_ENABLE_LLAMA_CPP AND (GPUMESH_ENABLE_CUDA OR GPUMESH_ENABLE_VULKAN))
        message(STATUS "GPUmesh GPU offload enabled: ${GPUMESH_LLAMA_CPP_GPU_ARGS}")
    endif()
    if(WIN32)
        target_link_libraries(gpumesh_llama_cpp_adapter PUBLIC ws2_32)
    endif()
    find_package(OpenMP QUIET)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(gpumesh_llama_cpp_adapter PUBLIC OpenMP::OpenMP_CXX)
    endif()
endif()

# Standalone mock worker process executable
add_executable(gpumesh_mock_worker
    "${CMAKE_CURRENT_SOURCE_DIR}/worker/src/mock_worker_main.cpp"
)
target_link_libraries(gpumesh_mock_worker PRIVATE gpumesh_worker_lib gpumesh_mock_backend gpumesh_daemon_lib)
target_compile_features(gpumesh_mock_worker PRIVATE cxx_std_20)
gpumesh_apply_warnings(gpumesh_mock_worker)

# GPUmesh v2.1 Worker Daemon library & executable (local AF_UNIX IPC, process supervision, OpenSSL identity)
find_package(OpenSSL QUIET)
if(NOT OpenSSL_FOUND AND WIN32)
    get_filename_component(_gpumesh_cxx_bin "${CMAKE_CXX_COMPILER}" DIRECTORY)
    get_filename_component(_ucrt_root "${_gpumesh_cxx_bin}/.." ABSOLUTE)
    if(EXISTS "${_ucrt_root}/include/openssl/ssl.h")
        set(OPENSSL_ROOT_DIR "${_ucrt_root}")
        find_package(OpenSSL QUIET HINTS "${_ucrt_root}")
    endif()
endif()

add_library(gpumesh_daemon_lib STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/daemon/src/local_ipc.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/daemon/src/process_supervisor.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/daemon/src/node_identity.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/daemon/src/worker_daemon.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/daemon/src/daemon_control.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/daemon/src/daemon_enrollment.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/daemon/src/daemon_supervisor_loop.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/daemon/src/daemon_supervisor.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/daemon/src/daemon_control_client.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/daemon/src/daemon_command_dispatcher.cpp"
)
target_include_directories(gpumesh_daemon_lib
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/daemon/include"
)
target_link_libraries(gpumesh_daemon_lib
    PUBLIC
        gpumesh_core
        gpumesh_transport
        Threads::Threads
)
if(OpenSSL_FOUND)
    target_link_libraries(gpumesh_transport PUBLIC OpenSSL::SSL OpenSSL::Crypto)
    target_link_libraries(gpumesh_daemon_lib PUBLIC OpenSSL::SSL OpenSSL::Crypto)
else()
    get_filename_component(_gpumesh_cxx_bin "${CMAKE_CXX_COMPILER}" DIRECTORY)
    get_filename_component(_ucrt_root "${_gpumesh_cxx_bin}/.." ABSOLUTE)
    find_path(GPUMESH_OPENSSL_INCLUDE_DIR NAMES openssl/ssl.h HINTS "${_ucrt_root}/include")
    find_library(GPUMESH_OPENSSL_SSL_LIBRARY NAMES ssl libssl HINTS "${_ucrt_root}/lib")
    find_library(GPUMESH_OPENSSL_CRYPTO_LIBRARY NAMES crypto libcrypto HINTS "${_ucrt_root}/lib")
    if(NOT GPUMESH_OPENSSL_INCLUDE_DIR OR NOT GPUMESH_OPENSSL_SSL_LIBRARY OR NOT GPUMESH_OPENSSL_CRYPTO_LIBRARY)
        message(FATAL_ERROR "OpenSSL is required to build gpumesh_daemon_lib")
    endif()
    target_include_directories(gpumesh_transport PUBLIC "${GPUMESH_OPENSSL_INCLUDE_DIR}")
    target_link_libraries(gpumesh_transport PUBLIC
        "${GPUMESH_OPENSSL_SSL_LIBRARY}"
        "${GPUMESH_OPENSSL_CRYPTO_LIBRARY}"
    )
    target_include_directories(gpumesh_daemon_lib PUBLIC "${GPUMESH_OPENSSL_INCLUDE_DIR}")
    target_link_libraries(gpumesh_daemon_lib PUBLIC
        "${GPUMESH_OPENSSL_SSL_LIBRARY}"
        "${GPUMESH_OPENSSL_CRYPTO_LIBRARY}"
    )
endif()
if(WIN32)
    target_link_libraries(gpumesh_transport PUBLIC crypt32)
    target_link_libraries(gpumesh_daemon_lib PUBLIC ws2_32 bcrypt crypt32)
endif()
target_compile_features(gpumesh_daemon_lib PUBLIC cxx_std_20)
gpumesh_apply_warnings(gpumesh_daemon_lib)

# Optional gRPC++ / Protobuf control-plane client for unified Spring Boot coordinator (:9444 / :9443).
set(GPUMESH_GRPC_ACTIVE OFF)
if(GPUMESH_ENABLE_GRPC)
    if(WIN32)
        get_filename_component(_gpumesh_cxx_bin "${CMAKE_CXX_COMPILER}" DIRECTORY)
        get_filename_component(_ucrt_root "${_gpumesh_cxx_bin}/.." ABSOLUTE)
        if(EXISTS "${_ucrt_root}/include/zlib.h")
            set(ZLIB_ROOT "${_ucrt_root}")
            set(ZLIB_INCLUDE_DIR "${_ucrt_root}/include" CACHE PATH "zlib include dir" FORCE)
            if(EXISTS "${_ucrt_root}/lib/libz.dll.a")
                set(ZLIB_LIBRARY "${_ucrt_root}/lib/libz.dll.a" CACHE FILEPATH "zlib library" FORCE)
            elseif(EXISTS "${_ucrt_root}/lib/libz.a")
                set(ZLIB_LIBRARY "${_ucrt_root}/lib/libz.a" CACHE FILEPATH "zlib library" FORCE)
            endif()
        endif()
    endif()
    find_package(ZLIB QUIET)
    find_package(Protobuf CONFIG QUIET)
    find_package(gRPC CONFIG QUIET)
    if(NOT Protobuf_FOUND)
        find_package(Protobuf QUIET)
    endif()
    set(_gpumesh_proto_file "${CMAKE_CURRENT_SOURCE_DIR}/../shared/protobuf/gpumesh_v2_control.proto")
    find_program(_gpumesh_protoc NAMES protoc)
    find_program(_gpumesh_grpc_cpp_plugin NAMES grpc_cpp_plugin)
    if(Protobuf_FOUND AND gRPC_FOUND AND EXISTS "${_gpumesh_proto_file}" AND _gpumesh_protoc AND _gpumesh_grpc_cpp_plugin)
        set(_gpumesh_gen_dir "${CMAKE_CURRENT_BINARY_DIR}/generated")
        file(MAKE_DIRECTORY "${_gpumesh_gen_dir}")
        set(_gpumesh_pb_cc "${_gpumesh_gen_dir}/gpumesh_v2_control.pb.cc")
        set(_gpumesh_pb_h "${_gpumesh_gen_dir}/gpumesh_v2_control.pb.h")
        set(_gpumesh_grpc_cc "${_gpumesh_gen_dir}/gpumesh_v2_control.grpc.pb.cc")
        set(_gpumesh_grpc_h "${_gpumesh_gen_dir}/gpumesh_v2_control.grpc.pb.h")
        add_custom_command(
            OUTPUT "${_gpumesh_pb_cc}" "${_gpumesh_pb_h}" "${_gpumesh_grpc_cc}" "${_gpumesh_grpc_h}"
            COMMAND "${_gpumesh_protoc}"
                "--proto_path=${CMAKE_CURRENT_SOURCE_DIR}/../shared/protobuf"
                "--cpp_out=${_gpumesh_gen_dir}"
                "--grpc_out=${_gpumesh_gen_dir}"
                "--plugin=protoc-gen-grpc=${_gpumesh_grpc_cpp_plugin}"
                "${_gpumesh_proto_file}"
            DEPENDS "${_gpumesh_proto_file}"
            COMMENT "Generating C++ protobuf/gRPC stubs for gpumesh_v2_control.proto"
            VERBATIM
        )
        add_library(gpumesh_control_grpc_proto STATIC
            "${_gpumesh_pb_cc}"
            "${_gpumesh_grpc_cc}"
        )
        target_include_directories(gpumesh_control_grpc_proto PUBLIC "${_gpumesh_gen_dir}")
        target_link_libraries(gpumesh_control_grpc_proto PUBLIC gRPC::grpc++ protobuf::libprotobuf)
        target_compile_features(gpumesh_control_grpc_proto PUBLIC cxx_std_20)

        target_sources(gpumesh_daemon_lib PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/daemon/src/daemon_grpc_client.cpp")
        target_compile_definitions(gpumesh_daemon_lib PUBLIC GPUMESH_ENABLE_GRPC=1)
        target_link_libraries(gpumesh_daemon_lib PUBLIC gpumesh_control_grpc_proto gRPC::grpc++ protobuf::libprotobuf)
        set(GPUMESH_GRPC_ACTIVE ON)
        message(STATUS "GPUmesh gRPC++ control-plane client enabled (protoc=${_gpumesh_protoc})")
    else()
        message(STATUS "GPUmesh gRPC++ disabled (Protobuf/gRPC/plugin or proto missing)")
    endif()
endif()

add_executable(gpumesh-worker-daemon
    "${CMAKE_CURRENT_SOURCE_DIR}/daemon/src/worker_daemon_main.cpp"
)
target_link_libraries(gpumesh-worker-daemon PRIVATE gpumesh_daemon_lib)
target_compile_features(gpumesh-worker-daemon PRIVATE cxx_std_20)
gpumesh_apply_warnings(gpumesh-worker-daemon)

if(GPUMESH_BUILD_TESTS)
    enable_testing()

    add_executable(gpumesh_test_contracts
        "${CMAKE_CURRENT_SOURCE_DIR}/../tests/unit/test_contracts.cpp"
    )
    target_link_libraries(gpumesh_test_contracts PRIVATE gpumesh_core)
    gpumesh_apply_warnings(gpumesh_test_contracts)
    add_test(NAME gpumesh_test_contracts COMMAND gpumesh_test_contracts)

    add_executable(gpumesh_test_wire_v2
        "${CMAKE_CURRENT_SOURCE_DIR}/../tests/unit/test_wire_v2.cpp"
    )
    target_link_libraries(gpumesh_test_wire_v2 PRIVATE gpumesh_core)
    gpumesh_apply_warnings(gpumesh_test_wire_v2)
    add_test(NAME gpumesh_test_wire_v2 COMMAND gpumesh_test_wire_v2)

    add_executable(gpumesh_test_win_uds
        "${CMAKE_CURRENT_SOURCE_DIR}/../tests/unit/test_win_uds.cpp"
    )
    target_link_libraries(gpumesh_test_win_uds PRIVATE gpumesh_core Threads::Threads)
    if(WIN32)
        target_link_libraries(gpumesh_test_win_uds PRIVATE ws2_32)
    endif()
    gpumesh_apply_warnings(gpumesh_test_win_uds)
    add_test(NAME gpumesh_test_win_uds COMMAND gpumesh_test_win_uds)

    add_executable(gpumesh_test_worker_daemon
        "${CMAKE_CURRENT_SOURCE_DIR}/../tests/unit/test_worker_daemon.cpp"
    )
    target_link_libraries(gpumesh_test_worker_daemon PRIVATE gpumesh_daemon_lib Threads::Threads)
    gpumesh_apply_warnings(gpumesh_test_worker_daemon)
    add_test(NAME gpumesh_test_worker_daemon COMMAND gpumesh_test_worker_daemon)

    add_executable(gpumesh_test_daemon_control
        "${CMAKE_CURRENT_SOURCE_DIR}/../tests/unit/test_daemon_control.cpp"
    )
    target_link_libraries(gpumesh_test_daemon_control PRIVATE gpumesh_daemon_lib Threads::Threads)
    gpumesh_apply_warnings(gpumesh_test_daemon_control)
    add_test(NAME gpumesh_test_daemon_control COMMAND gpumesh_test_daemon_control)

    add_executable(gpumesh_test_daemon_enrollment
        "${CMAKE_CURRENT_SOURCE_DIR}/../tests/unit/test_daemon_enrollment.cpp"
    )
    target_link_libraries(gpumesh_test_daemon_enrollment PRIVATE gpumesh_daemon_lib Threads::Threads)
    gpumesh_apply_warnings(gpumesh_test_daemon_enrollment)
    add_test(NAME gpumesh_test_daemon_enrollment COMMAND gpumesh_test_daemon_enrollment)

    add_executable(gpumesh_test_worker_kill_recovery
        "${CMAKE_CURRENT_SOURCE_DIR}/../tests/unit/test_worker_kill_recovery.cpp"
    )
    target_link_libraries(gpumesh_test_worker_kill_recovery PRIVATE gpumesh_daemon_lib Threads::Threads)
    gpumesh_apply_warnings(gpumesh_test_worker_kill_recovery)
    add_test(NAME gpumesh_test_worker_kill_recovery COMMAND gpumesh_test_worker_kill_recovery)

    add_executable(gpumesh_test_daemon_supervisor
        "${CMAKE_CURRENT_SOURCE_DIR}/../tests/unit/test_daemon_supervisor.cpp"
    )
    target_link_libraries(gpumesh_test_daemon_supervisor PRIVATE gpumesh_daemon_lib Threads::Threads)
    target_compile_definitions(gpumesh_test_daemon_supervisor PRIVATE
        GPUMESH_MOCK_WORKER_PATH="$<TARGET_FILE:gpumesh_mock_worker>"
    )
    gpumesh_apply_warnings(gpumesh_test_daemon_supervisor)
    add_test(NAME gpumesh_test_daemon_supervisor COMMAND gpumesh_test_daemon_supervisor)

    add_executable(gpumesh_test_mtls_transport
        "${CMAKE_CURRENT_SOURCE_DIR}/../tests/unit/test_mtls_transport.cpp"
    )
    target_link_libraries(gpumesh_test_mtls_transport PRIVATE gpumesh_transport Threads::Threads)
    gpumesh_apply_warnings(gpumesh_test_mtls_transport)
    add_test(NAME gpumesh_test_mtls_transport COMMAND gpumesh_test_mtls_transport)

    add_executable(gpumesh_test_mock_backend
        "${CMAKE_CURRENT_SOURCE_DIR}/../tests/unit/test_mock_backend.cpp"
    )
    target_link_libraries(gpumesh_test_mock_backend PRIVATE gpumesh_mock_backend Threads::Threads)
    gpumesh_apply_warnings(gpumesh_test_mock_backend)
    add_test(NAME gpumesh_test_mock_backend COMMAND gpumesh_test_mock_backend)

    add_executable(gpumesh_test_batch_scheduler
        "${CMAKE_CURRENT_SOURCE_DIR}/../tests/unit/test_batch_scheduler.cpp"
    )
    target_link_libraries(gpumesh_test_batch_scheduler PRIVATE gpumesh_execution gpumesh_mock_backend Threads::Threads)
    gpumesh_apply_warnings(gpumesh_test_batch_scheduler)
    add_test(NAME gpumesh_test_batch_scheduler COMMAND gpumesh_test_batch_scheduler)

    add_executable(gpumesh_test_paged_kv
        "${CMAKE_CURRENT_SOURCE_DIR}/../tests/unit/test_paged_kv.cpp"
    )
    target_link_libraries(gpumesh_test_paged_kv PRIVATE gpumesh_execution Threads::Threads)
    gpumesh_apply_warnings(gpumesh_test_paged_kv)
    add_test(NAME gpumesh_test_paged_kv COMMAND gpumesh_test_paged_kv)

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

    add_executable(gpumesh_test_mtls_ring_v2
        "${CMAKE_CURRENT_SOURCE_DIR}/../tests/simulation/test_mtls_ring_v2.cpp"
    )
    target_link_libraries(gpumesh_test_mtls_ring_v2
        PRIVATE
            gpumesh_worker_lib
            gpumesh_mock_backend
            gpumesh_transport
            Threads::Threads
    )
    gpumesh_apply_warnings(gpumesh_test_mtls_ring_v2)
    add_test(NAME gpumesh_test_mtls_ring_v2 COMMAND gpumesh_test_mtls_ring_v2)

    add_executable(gpumesh_test_continuous_batching
        "${CMAKE_CURRENT_SOURCE_DIR}/../tests/simulation/test_continuous_batching.cpp"
    )
    target_link_libraries(gpumesh_test_continuous_batching
        PRIVATE
            gpumesh_worker_lib
            gpumesh_mock_backend
            gpumesh_transport
            Threads::Threads
    )
    gpumesh_apply_warnings(gpumesh_test_continuous_batching)
    add_test(NAME gpumesh_test_continuous_batching COMMAND gpumesh_test_continuous_batching)

    add_executable(gpumesh_test_batch_node_loss_soak
        "${CMAKE_CURRENT_SOURCE_DIR}/../tests/simulation/test_batch_node_loss_soak.cpp"
    )
    target_link_libraries(gpumesh_test_batch_node_loss_soak
        PRIVATE
            gpumesh_worker_lib
            gpumesh_mock_backend
            gpumesh_transport
            Threads::Threads
    )
    gpumesh_apply_warnings(gpumesh_test_batch_node_loss_soak)
    add_test(NAME gpumesh_test_batch_node_loss_soak COMMAND gpumesh_test_batch_node_loss_soak)

    add_executable(gpumesh_test_gguf_manifest
        "${CMAKE_CURRENT_SOURCE_DIR}/../tests/unit/test_gguf_manifest.cpp"
    )
    target_link_libraries(gpumesh_test_gguf_manifest PRIVATE gpumesh_model_loader gpumesh_artifact_cache)
    gpumesh_apply_warnings(gpumesh_test_gguf_manifest)
    add_test(NAME gpumesh_test_gguf_manifest COMMAND gpumesh_test_gguf_manifest)

    add_executable(gpumesh_test_session_coordinator
        "${CMAKE_CURRENT_SOURCE_DIR}/../tests/unit/test_session_coordinator.cpp"
    )
    target_link_libraries(gpumesh_test_session_coordinator PRIVATE gpumesh_scheduler_lib)
    gpumesh_apply_warnings(gpumesh_test_session_coordinator)
    add_test(NAME gpumesh_test_session_coordinator COMMAND gpumesh_test_session_coordinator)

    add_executable(gpumesh_test_synthetic_gguf_loader
        "${CMAKE_CURRENT_SOURCE_DIR}/../tests/unit/test_synthetic_gguf_loader.cpp"
    )
    target_link_libraries(gpumesh_test_synthetic_gguf_loader PRIVATE gpumesh_llama_cpp_adapter gpumesh_model_loader)
    gpumesh_apply_warnings(gpumesh_test_synthetic_gguf_loader)
    add_test(NAME gpumesh_test_synthetic_gguf_loader COMMAND gpumesh_test_synthetic_gguf_loader)

    add_executable(gpumesh_test_artifact_cache
        "${CMAKE_CURRENT_SOURCE_DIR}/../tests/unit/test_artifact_cache.cpp"
    )
    target_link_libraries(gpumesh_test_artifact_cache PRIVATE gpumesh_artifact_cache gpumesh_model_loader)
    gpumesh_apply_warnings(gpumesh_test_artifact_cache)
    add_test(NAME gpumesh_test_artifact_cache COMMAND gpumesh_test_artifact_cache)

    add_executable(gpumesh_test_artifact_mtls_client
        "${CMAKE_CURRENT_SOURCE_DIR}/../tests/unit/test_artifact_mtls_client.cpp"
    )
    target_link_libraries(gpumesh_test_artifact_mtls_client PRIVATE gpumesh_artifact_cache gpumesh_model_loader Threads::Threads)
    gpumesh_apply_warnings(gpumesh_test_artifact_mtls_client)
    add_test(NAME gpumesh_test_artifact_mtls_client COMMAND gpumesh_test_artifact_mtls_client)

    add_executable(gpumesh_test_e2e_recovery_sim
        "${CMAKE_CURRENT_SOURCE_DIR}/../tests/simulation/test_e2e_recovery_sim.cpp"
    )
    target_link_libraries(gpumesh_test_e2e_recovery_sim
        PRIVATE
            gpumesh_worker_lib
            gpumesh_mock_backend
            gpumesh_scheduler_lib
            Threads::Threads
    )
    gpumesh_apply_warnings(gpumesh_test_e2e_recovery_sim)
    add_test(NAME gpumesh_test_e2e_recovery_sim COMMAND gpumesh_test_e2e_recovery_sim)

    add_executable(gpumesh_test_architecture_registry
        "${CMAKE_CURRENT_SOURCE_DIR}/../tests/unit/test_architecture_registry.cpp"
    )
    target_link_libraries(gpumesh_test_architecture_registry
        PRIVATE
            gpumesh_model_loader
            gpumesh_llama_cpp_adapter
    )
    gpumesh_apply_warnings(gpumesh_test_architecture_registry)
    add_test(NAME gpumesh_test_architecture_registry COMMAND gpumesh_test_architecture_registry)

    add_executable(gpumesh_test_gpu_offload
        "${CMAKE_CURRENT_SOURCE_DIR}/../tests/unit/test_gpu_offload.cpp"
    )
    target_link_libraries(gpumesh_test_gpu_offload
        PRIVATE
            gpumesh_core
            gpumesh_llama_cpp_adapter
    )
    gpumesh_apply_warnings(gpumesh_test_gpu_offload)
    add_test(NAME gpumesh_test_gpu_offload COMMAND gpumesh_test_gpu_offload)

    add_executable(gpumesh_bench_pipeline
        "${CMAKE_CURRENT_SOURCE_DIR}/../tests/performance/bench_pipeline_transport.cpp"
    )
    target_link_libraries(gpumesh_bench_pipeline
        PRIVATE
            gpumesh_core
            gpumesh_transport
            Threads::Threads
    )
    gpumesh_apply_warnings(gpumesh_bench_pipeline)
    add_test(NAME gpumesh_bench_pipeline COMMAND gpumesh_bench_pipeline)

    add_executable(gpumesh_bench_mtls
        "${CMAKE_CURRENT_SOURCE_DIR}/../tests/performance/bench_mtls_transport.cpp"
    )
    target_link_libraries(gpumesh_bench_mtls
        PRIVATE
            gpumesh_core
            gpumesh_transport
            Threads::Threads
    )
    gpumesh_apply_warnings(gpumesh_bench_mtls)
    add_test(NAME gpumesh_bench_mtls COMMAND gpumesh_bench_mtls)

    if(GPUMESH_ENABLE_LLAMA_CPP)
        # Standalone live llama.cpp worker process (used by CoordinatorMain --mode llama)
        add_executable(gpumesh_llama_worker
            "${CMAKE_CURRENT_SOURCE_DIR}/worker/src/llama_worker_main.cpp"
        )
        target_link_libraries(gpumesh_llama_worker
            PRIVATE
                gpumesh_worker_lib
                gpumesh_llama_cpp_adapter
        )
        target_compile_features(gpumesh_llama_worker PRIVATE cxx_std_20)
        gpumesh_apply_warnings(gpumesh_llama_worker)
        if(WIN32)
            target_link_libraries(gpumesh_llama_worker PRIVATE ws2_32)
        endif()

        add_executable(gpumesh_test_llama_cpp_live
            "${CMAKE_CURRENT_SOURCE_DIR}/../tests/unit/test_llama_cpp_live.cpp"
        )
        target_link_libraries(gpumesh_test_llama_cpp_live PRIVATE gpumesh_llama_cpp_adapter)
        target_compile_definitions(gpumesh_test_llama_cpp_live PRIVATE
            GPUMESH_TEST_MODEL_PATH="${CMAKE_CURRENT_SOURCE_DIR}/../models/test-models/Llama-3.2-1B-Instruct-Q4_K_M.gguf"
        )
        gpumesh_apply_warnings(gpumesh_test_llama_cpp_live)
        add_test(NAME gpumesh_test_llama_cpp_live COMMAND gpumesh_test_llama_cpp_live)
        # Make CTest pick up the MSYS2 UCRT64 runtime DLLs (libgomp/libstdc++) ahead of
        # other Mingw DLL folders on PATH (needed on Windows hosts).
        if(WIN32 AND CMAKE_VERSION VERSION_GREATER_EQUAL 3.22)
            get_filename_component(_gpumesh_mingw_bin "${CMAKE_CXX_COMPILER}" DIRECTORY)
            set_tests_properties(gpumesh_test_llama_cpp_live PROPERTIES
                ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${_gpumesh_mingw_bin}")
        endif()

        add_executable(gpumesh_test_llama_cpp_recovery
            "${CMAKE_CURRENT_SOURCE_DIR}/../tests/simulation/test_llama_cpp_recovery.cpp"
        )
        target_link_libraries(gpumesh_test_llama_cpp_recovery
            PRIVATE
                gpumesh_llama_cpp_adapter
                gpumesh_worker_lib
                gpumesh_scheduler_lib
                Threads::Threads
        )
        target_compile_definitions(gpumesh_test_llama_cpp_recovery PRIVATE
            GPUMESH_TEST_MODEL_PATH="${CMAKE_CURRENT_SOURCE_DIR}/../models/test-models/Llama-3.2-1B-Instruct-Q4_K_M.gguf"
        )
        gpumesh_apply_warnings(gpumesh_test_llama_cpp_recovery)
        add_test(NAME gpumesh_test_llama_cpp_recovery COMMAND gpumesh_test_llama_cpp_recovery)
        if(WIN32 AND CMAKE_VERSION VERSION_GREATER_EQUAL 3.22)
            get_filename_component(_gpumesh_mingw_bin "${CMAKE_CXX_COMPILER}" DIRECTORY)
            set_tests_properties(gpumesh_test_llama_cpp_recovery PROPERTIES
                ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${_gpumesh_mingw_bin}")
        endif()
    endif()
endif()
