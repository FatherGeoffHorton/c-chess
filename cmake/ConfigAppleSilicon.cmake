# ConfigAppleSilicon.cmake — Apple Silicon (ARM) build configuration.
#
# Include this from a top-level CMakeLists.txt when targeting macOS ARM.
# Sets up MPS-aware flags and disables x86-only intrinsics.

if(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64")
    message(STATUS "Configuring for Apple Silicon (arm64)")
    set(CMAKE_OSX_ARCHITECTURES "arm64" CACHE STRING "" FORCE)
    add_compile_options(-mcpu=apple-m1)
endif()
