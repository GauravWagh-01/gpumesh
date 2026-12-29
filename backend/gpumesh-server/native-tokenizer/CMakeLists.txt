cmake_minimum_required(VERSION 3.20)
project(gpumesh_tokenizer_sidecar VERSION 0.1.0 LANGUAGES CXX)

set(GPUMESH_LLAMA_CPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../third_party/llama.cpp"
    CACHE PATH "Path to the local llama.cpp clone")
set(GPUMESH_LLAMA_CPP_BUILD_DIR "${GPUMESH_LLAMA_CPP_DIR}/build"
    CACHE PATH "Path to the prebuilt llama.cpp CMake build directory")

get_filename_component(GPUMESH_LLAMA_CPP_DIR "${GPUMESH_LLAMA_CPP_DIR}" ABSOLUTE)
get_filename_component(GPUMESH_LLAMA_CPP_BUILD_DIR "${GPUMESH_LLAMA_CPP_BUILD_DIR}" ABSOLUTE)

if(NOT EXISTS "${GPUMESH_LLAMA_CPP_DIR}/include/llama.h")
    message(FATAL_ERROR
        "llama.h was not found under '${GPUMESH_LLAMA_CPP_DIR}/include'. "
        "Set GPUMESH_LLAMA_CPP_DIR to the local llama.cpp checkout.")
endif()

set(GPUMESH_LLAMA_CPP_LIBRARIES
    "${GPUMESH_LLAMA_CPP_BUILD_DIR}/src/libllama.a"
    "${GPUMESH_LLAMA_CPP_BUILD_DIR}/ggml/src/ggml.a"
    "${GPUMESH_LLAMA_CPP_BUILD_DIR}/ggml/src/ggml-cpu.a"
    "${GPUMESH_LLAMA_CPP_BUILD_DIR}/ggml/src/ggml-base.a"
)

foreach(_gpumesh_vk_lib
    "${GPUMESH_LLAMA_CPP_BUILD_DIR}/ggml/src/ggml-vulkan/ggml-vulkan.a"
    "${GPUMESH_LLAMA_CPP_BUILD_DIR}/ggml/src/ggml-vulkan/libggml-vulkan.a")
    if(EXISTS "${_gpumesh_vk_lib}")
        list(APPEND GPUMESH_LLAMA_CPP_LIBRARIES "${_gpumesh_vk_lib}")
        find_library(GPUMESH_VULKAN_LIB NAMES vulkan-1 vulkan)
        if(GPUMESH_VULKAN_LIB)
            list(APPEND GPUMESH_LLAMA_CPP_LIBRARIES "${GPUMESH_VULKAN_LIB}")
        endif()
        find_library(GPUMESH_SHADERC_LIB NAMES shaderc_shared shaderc_combined)
        if(GPUMESH_SHADERC_LIB)
            list(APPEND GPUMESH_LLAMA_CPP_LIBRARIES "${GPUMESH_SHADERC_LIB}")
        endif()
        break()
    endif()
endforeach()

foreach(_gpumesh_llama_lib IN LISTS GPUMESH_LLAMA_CPP_LIBRARIES)
    if(NOT EXISTS "${_gpumesh_llama_lib}")
        message(FATAL_ERROR
            "Prebuilt llama.cpp static library '${_gpumesh_llama_lib}' was not found. "
            "Build llama.cpp first or set GPUMESH_LLAMA_CPP_BUILD_DIR.")
    endif()
endforeach()

find_package(Threads REQUIRED)
find_package(OpenMP QUIET)

add_executable(gpumesh_tokenizer_sidecar
    "${CMAKE_CURRENT_SOURCE_DIR}/src/tokenizer_sidecar_main.cpp"
)

target_compile_features(gpumesh_tokenizer_sidecar PRIVATE cxx_std_20)
target_include_directories(gpumesh_tokenizer_sidecar PRIVATE
    "${GPUMESH_LLAMA_CPP_DIR}/include"
    "${GPUMESH_LLAMA_CPP_DIR}/ggml/include"
)

target_link_libraries(gpumesh_tokenizer_sidecar PRIVATE
    ${GPUMESH_LLAMA_CPP_LIBRARIES}
    Threads::Threads
)

if(WIN32)
    target_link_libraries(gpumesh_tokenizer_sidecar PRIVATE ws2_32)
endif()

if(OpenMP_CXX_FOUND)
    target_link_libraries(gpumesh_tokenizer_sidecar PRIVATE OpenMP::OpenMP_CXX)
endif()

if(MSVC)
    target_compile_options(gpumesh_tokenizer_sidecar PRIVATE /W4 /permissive-)
else()
    target_compile_options(gpumesh_tokenizer_sidecar PRIVATE -Wall -Wextra -Wpedantic)
endif()
