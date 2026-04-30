cmake_minimum_required(VERSION 3.18)
project(chess_infer_onnx LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_SOURCE_DIR}/../../cmake")
find_package(ONNXRuntime REQUIRED)

add_library(chess_infer_onnx STATIC infer.cpp)
target_include_directories(chess_infer_onnx PUBLIC ${ONNXRuntime_INCLUDE_DIRS})
target_link_libraries(chess_infer_onnx PUBLIC ${ONNXRuntime_LIBRARIES})
