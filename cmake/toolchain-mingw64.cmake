# cmake/toolchain-mingw64.cmake — Cross-compile Linux → Windows x86-64
#
# Prerequisites on Fedora:
#   sudo dnf install mingw64-gcc-c++ mingw64-winpthreads-static
#
# Usage:
#   cmake -B build-win \
#     -DCMAKE_TOOLCHAIN_FILE=cmake/toolchain-mingw64.cmake \
#     -DWIN_PYTHON_PREFIX=/mnt/c/Users/YOU/miniconda3/envs/AI
#   cmake --build build-win
#
# WIN_PYTHON_PREFIX must point to the root of the Windows conda AI environment.
# From WSL2 the Windows filesystem is at /mnt/c/..., so no copying is needed.

set(CMAKE_SYSTEM_NAME      Windows)
set(CMAKE_SYSTEM_PROCESSOR AMD64)

set(CMAKE_C_COMPILER   x86_64-w64-mingw32-gcc)
set(CMAKE_CXX_COMPILER x86_64-w64-mingw32-g++)
set(CMAKE_RC_COMPILER  x86_64-w64-mingw32-windres)

# Search the host for build tools; only the MinGW sysroot for libs/headers
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
