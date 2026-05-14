set(_SOURCES
    src/position.cpp
    src/features.cpp
    src/eval.cpp
    src/search.cpp
    src/syzygy.cpp
    src/bindings.cpp
)

if(CMAKE_CROSSCOMPILING AND CMAKE_SYSTEM_NAME STREQUAL "Windows")
    # ── Cross-compilation (MinGW on Linux → Windows .pyd) ────────────────────
    # pybind11_add_module is unavailable when PYBIND11_NOPYTHON=ON, so we
    # wire pybind11 headers + Windows Python manually.
    add_library(chess_engine MODULE ${_SOURCES})

    target_include_directories(chess_engine PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${chess_lib_SOURCE_DIR}/include
        "${WIN_PYTHON_PREFIX}/include"          # Python.h from conda env
    )
    target_include_directories(chess_engine SYSTEM PRIVATE
        ${pybind11_SOURCE_DIR}/include          # pybind11/pybind11.h
    )

    target_compile_features(chess_engine PRIVATE cxx_std_20)

    # Link against python311.lib (MSVC import library; MinGW understands it)
    target_link_directories(chess_engine PRIVATE "${WIN_PYTHON_PREFIX}/libs")
    target_link_libraries(chess_engine PRIVATE python311 fathom_static)

    # Statically link libgcc and libstdc++.
    # libwinpthread cannot be fully statically absorbed — ship the DLL instead.
    target_link_options(chess_engine PRIVATE -static-libgcc -static-libstdc++)

    set_target_properties(chess_engine PROPERTIES
        PREFIX  ""
        SUFFIX  ".pyd"
    )

    # Copy libwinpthread-1.dll next to the .pyd so Windows finds it on load.
    set(_MINGW_BIN /usr/x86_64-w64-mingw32/sys-root/mingw/bin)
    add_custom_command(TARGET chess_engine POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${_MINGW_BIN}/libwinpthread-1.dll"
            "${CMAKE_SOURCE_DIR}/python/engine/libwinpthread-1.dll"
        COMMENT "Copying libwinpthread-1.dll to python/engine/"
    )

else()
    # ── Native build (macOS / Linux / Windows MSVC) ──────────────────────────
    pybind11_add_module(chess_engine ${_SOURCES})

    target_include_directories(chess_engine PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${chess_lib_SOURCE_DIR}/include
    )

    target_compile_features(chess_engine PRIVATE cxx_std_20)
    target_link_libraries(chess_engine PRIVATE fathom_static)

    if(MINGW)
        target_link_options(chess_engine PRIVATE
            -static-libgcc -static-libstdc++)
    endif()
endif()

# ── Output directory (both paths) ────────────────────────────────────────────
set_target_properties(chess_engine PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/python/engine"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/python/engine"
)

foreach(cfg IN LISTS CMAKE_CONFIGURATION_TYPES)
    string(TOUPPER "${cfg}" cfg_upper)
    set_target_properties(chess_engine PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY_${cfg_upper} "${CMAKE_SOURCE_DIR}/python/engine"
        RUNTIME_OUTPUT_DIRECTORY_${cfg_upper} "${CMAKE_SOURCE_DIR}/python/engine"
    )
endforeach()
