cmake_minimum_required(VERSION 3.18)
project(chess_infer_trt LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)

# TODO: find_package(TensorRT REQUIRED) and wire up CUDA
add_library(chess_infer_trt STATIC infer_trt.cpp build_engine.cpp)
