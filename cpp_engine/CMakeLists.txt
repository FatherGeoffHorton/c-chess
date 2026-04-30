pybind11_add_module(chess_engine
    src/position.cpp
    src/features.cpp
    src/eval.cpp
    src/search.cpp
    src/bindings.cpp
)

target_include_directories(chess_engine PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${chess_lib_SOURCE_DIR}/include
)

target_compile_features(chess_engine PRIVATE cxx_std_20)

# Output directly into python/engine/ so it can be imported without extra setup
set_target_properties(chess_engine PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/python/engine"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/python/engine"
)

# Multi-config generators (Visual Studio, Xcode)
foreach(cfg IN LISTS CMAKE_CONFIGURATION_TYPES)
    string(TOUPPER "${cfg}" cfg_upper)
    set_target_properties(chess_engine PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY_${cfg_upper} "${CMAKE_SOURCE_DIR}/python/engine"
        RUNTIME_OUTPUT_DIRECTORY_${cfg_upper} "${CMAKE_SOURCE_DIR}/python/engine"
    )
endforeach()
