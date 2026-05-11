cmake_minimum_required(VERSION 3.18)
project(c_chess LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(FetchContent)

# Disservin chess library (header-only)
FetchContent_Declare(
    chess_lib
    GIT_REPOSITORY https://github.com/Disservin/chess-library.git
    GIT_TAG        master
    GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(chess_lib)

# pybind11
FetchContent_Declare(
    pybind11
    GIT_REPOSITORY https://github.com/pybind/pybind11.git
    GIT_TAG        v2.12.0
    GIT_SHALLOW    TRUE
)

if(CMAKE_CROSSCOMPILING AND CMAKE_SYSTEM_NAME STREQUAL "Windows")
    if(NOT WIN_PYTHON_PREFIX)
        message(FATAL_ERROR
            "Cross-compilation requires -DWIN_PYTHON_PREFIX=<conda AI env root>\n"
            "Example (WSL2): -DWIN_PYTHON_PREFIX=/mnt/c/Users/you/miniconda3/envs/AI")
    endif()
    # Suppress pybind11's Python search — Python is wired manually in cpp_engine
    set(PYBIND11_NOPYTHON ON CACHE BOOL "" FORCE)
endif()

FetchContent_MakeAvailable(pybind11)

add_subdirectory(cpp_engine)
