# cmake/toolchain-mingw64.cmake
# Cross-compile chess_engine.pyd for Windows x86-64 from a Linux host.
#
# Prerequisites (Fedora):
#   sudo dnf install mingw64-gcc-c++ mingw64-winpthreads-static
#
# Windows Python headers:
#   Download the Windows embeddable package from python.org (e.g. python-3.11.9-embed-amd64.zip)
#   AND the matching developer files zip (python-3.11.9-amd64.zip → extract include/ and libs/).
#   Set WIN_PYTHON_PREFIX below or pass -DWIN_PYTHON_PREFIX=<path> on the cmake command line.
#
# Usage:
#   cmake -B build-win \
#         -DCMAKE_TOOLCHAIN_FILE=cmake/toolchain-mingw64.cmake \
#         -DWIN_PYTHON_PREFIX=/path/to/win-python311
#   cmake --build build-win

set(CMAKE_SYSTEM_NAME Windows)
set(CMAKE_SYSTEM_PROCESSOR x86_64)

set(CMAKE_C_COMPILER   x86_64-w64-mingw32-gcc)
set(CMAKE_CXX_COMPILER x86_64-w64-mingw32-g++)
set(CMAKE_RC_COMPILER  x86_64-w64-mingw32-windres)

set(CMAKE_FIND_ROOT_PATH /usr/x86_64-w64-mingw32/sys-root/mingw)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)

# pybind11 needs Windows Python headers.  Point WIN_PYTHON_PREFIX at a directory
# that contains include/Python.h and libs/python311.lib (or python3.lib).
if(NOT DEFINED WIN_PYTHON_PREFIX)
    set(WIN_PYTHON_PREFIX "" CACHE PATH "Root of Windows Python install (include/ and libs/ subdirs)")
endif()

if(WIN_PYTHON_PREFIX)
    set(PYTHON_INCLUDE_DIR "${WIN_PYTHON_PREFIX}/include" CACHE PATH "")
    set(PYTHON_LIBRARY     "${WIN_PYTHON_PREFIX}/libs/python311.lib" CACHE FILEPATH "")
endif()

# pybind11 extension suffix for Windows
set(PYBIND11_PYTHON_VERSION 3.11)
