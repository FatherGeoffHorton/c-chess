cmake_minimum_required(VERSION 3.18)
project(c_chess LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(FetchContent)

# Never re-fetch once a dependency has been downloaded
set(FETCHCONTENT_UPDATES_DISCONNECTED TRUE)

# Disservin chess library (header-only) — pinned commit avoids branch-tracking fetches
FetchContent_Declare(
    chess_lib
    GIT_REPOSITORY https://github.com/Disservin/chess-library.git
    GIT_TAG        75b21b94d2ccc26ad5a13bbfa06da14001769a8d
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
FetchContent_MakeAvailable(pybind11)

add_subdirectory(cpp_engine)
