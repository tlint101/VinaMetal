cmake_minimum_required(VERSION 3.28)
project(vina_metal LANGUAGES CXX OBJCXX)

if(NOT APPLE)
    message(FATAL_ERROR "vina-metal requires macOS with Apple Metal support.")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_EXTENSIONS OFF)

# Force Apple's native Clang so macOS SDK Metal/Foundation frameworks & ARC work cleanly
find_package(Python 3.11 COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE NB_DIR
    RESULT_VARIABLE NB_RESULT
)
if(NOT NB_RESULT EQUAL 0)
    message(FATAL_ERROR "Failed to locate nanobind CMake directory via Python.")
endif()
list(APPEND CMAKE_PREFIX_PATH "${NB_DIR}")
find_package(nanobind CONFIG REQUIRED)

nanobind_add_module(
    _metal_core
    NB_STATIC
    cpp/bindings.cpp
    cpp/metal_context.mm
)

target_include_directories(_metal_core PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/cpp")

set_source_files_properties(
    cpp/metal_context.mm
    PROPERTIES COMPILE_FLAGS "-fobjc-arc -ObjC++"
)

target_compile_options(_metal_core PRIVATE -O3 -Wall -Wextra)

target_link_libraries(
    _metal_core
    PRIVATE
        "-framework Metal"
        "-framework Foundation"
)

install(
    TARGETS _metal_core
    LIBRARY DESTINATION vina_metal
    COMPONENT vina_metal_core
)
install(
    DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
    DESTINATION vina_metal
    COMPONENT vina_metal_core
    FILES_MATCHING PATTERN "*.metal"
)
