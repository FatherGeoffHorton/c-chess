# FindONNXRuntime.cmake — Locate the ONNX Runtime installation.
#
# Sets:
#   ONNXRuntime_FOUND
#   ONNXRuntime_INCLUDE_DIRS
#   ONNXRuntime_LIBRARIES

find_path(ONNXRuntime_INCLUDE_DIR
    NAMES onnxruntime/core/session/onnxruntime_cxx_api.h
    PATHS
        $ENV{ONNXRUNTIME_ROOT}/include
        /usr/local/include
        /usr/include
)

find_library(ONNXRuntime_LIBRARY
    NAMES onnxruntime
    PATHS
        $ENV{ONNXRUNTIME_ROOT}/lib
        /usr/local/lib
        /usr/lib
)

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(ONNXRuntime
    REQUIRED_VARS ONNXRuntime_INCLUDE_DIR ONNXRuntime_LIBRARY
)

if(ONNXRuntime_FOUND)
    set(ONNXRuntime_INCLUDE_DIRS ${ONNXRuntime_INCLUDE_DIR})
    set(ONNXRuntime_LIBRARIES    ${ONNXRuntime_LIBRARY})
endif()
